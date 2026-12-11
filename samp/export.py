"""PIT export that preserves learned BatchNorm state and verifies equivalence."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn


class ExportEquivalenceError(RuntimeError):
    pass


@dataclass(frozen=True)
class ExportVerification:
    batchnorm_layers_copied: int
    max_absolute_error: float
    mean_absolute_error: float
    predictions_equal: bool
    runtime_max_absolute_difference: float
    runtime_predictions_equal: bool
    reference_samples: int


@dataclass(frozen=True)
class _BatchNormState:
    convolution_path: str
    output_mask: Tensor
    weight: Tensor | None
    bias: Tensor | None
    running_mean: Tensor | None
    running_var: Tensor | None
    num_batches_tracked: Tensor | None
    affine: bool
    track_running_stats: bool
    training: bool


def _modes(model: nn.Module) -> dict[str, bool]:
    return {name: module.training for name, module in model.named_modules()}


def _restore_modes(model: nn.Module, modes: dict[str, bool]) -> None:
    for name, module in model.named_modules():
        if name in modes:
            module.training = modes[name]


def _normalize_fx_annotations(model: nn.Module) -> None:
    """Replace postponed string annotations that break FX pickling.

    The model files use ``from __future__ import annotations``.  PLiNIO preserves
    the resulting ``'Tensor'`` strings on FX placeholder/output nodes, while
    the current FX serializer expects every generated-code global to be an
    importable Python object and crashes on the string.  Node annotations do
    not affect execution, so resolving Tensor and dropping unknown strings is
    safe and makes the exported GraphModule serializable.
    """

    graph = getattr(model, "graph", None)
    recompile = getattr(model, "recompile", None)
    if graph is None or not callable(recompile):
        return
    changed = False
    for node in graph.nodes:
        if not isinstance(node.type, str):
            continue
        node.type = torch.Tensor if node.type in {"Tensor", "torch.Tensor"} else None
        changed = True
    if changed:
        recompile()


def _capture_batchnorm(pit_model: nn.Module) -> list[_BatchNormState]:
    from plinio.methods.pit.nn import PITConv2d

    seed = getattr(pit_model, "seed", pit_model)
    captures: list[_BatchNormState] = []
    for name, module in seed.named_modules():
        if not isinstance(module, PITConv2d):
            continue
        batchnorm = getattr(module, "bn", None)
        if batchnorm is None or bool(getattr(module, "fold_bn", False)):
            continue
        if not isinstance(batchnorm, nn.BatchNorm2d):
            raise ExportEquivalenceError(f"Unsupported BN attached to PIT layer {name}")
        captures.append(
            _BatchNormState(
                convolution_path=name,
                output_mask=module.features_mask.detach().bool().clone(),
                weight=None if batchnorm.weight is None else batchnorm.weight.detach().clone(),
                bias=None if batchnorm.bias is None else batchnorm.bias.detach().clone(),
                running_mean=None
                if batchnorm.running_mean is None
                else batchnorm.running_mean.detach().clone(),
                running_var=None
                if batchnorm.running_var is None
                else batchnorm.running_var.detach().clone(),
                num_batches_tracked=None
                if batchnorm.num_batches_tracked is None
                else batchnorm.num_batches_tracked.detach().clone(),
                affine=batchnorm.affine,
                track_running_stats=batchnorm.track_running_stats,
                training=batchnorm.training,
            )
        )
    return captures


@torch.no_grad()
def _copy_batchnorm(exported: nn.Module, captures: list[_BatchNormState]) -> None:
    for capture in captures:
        path = capture.convolution_path + "_exported_bn"
        try:
            target = exported.get_submodule(path)
        except AttributeError as exc:
            raise ExportEquivalenceError(f"Exported BatchNorm {path!r} is missing") from exc
        if not isinstance(target, nn.BatchNorm2d):
            raise ExportEquivalenceError(f"Exported module {path!r} is not BatchNorm2d")
        mask = capture.output_mask
        if int(mask.sum().item()) != target.num_features:
            raise ExportEquivalenceError(f"BatchNorm channel count differs at {path!r}")
        if target.affine != capture.affine or target.track_running_stats != capture.track_running_stats:
            raise ExportEquivalenceError(f"BatchNorm configuration differs at {path!r}")
        mask_device = (
            capture.weight.device
            if capture.weight is not None
            else capture.running_mean.device
            if capture.running_mean is not None
            else mask.device
        )
        selected = mask.to(mask_device)
        if capture.affine:
            assert capture.weight is not None and capture.bias is not None
            assert target.weight is not None and target.bias is not None
            target.weight.copy_(capture.weight[selected].to(target.weight))
            target.bias.copy_(capture.bias[selected].to(target.bias))
        if capture.track_running_stats:
            assert capture.running_mean is not None and capture.running_var is not None
            assert target.running_mean is not None and target.running_var is not None
            target.running_mean.copy_(capture.running_mean[selected].to(target.running_mean))
            target.running_var.copy_(capture.running_var[selected].to(target.running_var))
            if capture.num_batches_tracked is not None and target.num_batches_tracked is not None:
                target.num_batches_tracked.copy_(
                    capture.num_batches_tracked.to(target.num_batches_tracked)
                )
        target.training = capture.training


def _device_dtype(model: nn.Module) -> tuple[torch.device, torch.dtype]:
    for tensor in list(model.parameters()) + list(model.buffers()):
        if tensor.is_floating_point():
            return tensor.device, tensor.dtype
    raise ExportEquivalenceError("Model has no floating-point state")


def _arguments(inputs: Tensor | tuple[Any, ...]) -> tuple[Any, ...]:
    return inputs if isinstance(inputs, tuple) else (inputs,)


def _cpu_double(value: Any, samples: int) -> Any:
    if not isinstance(value, Tensor):
        return copy.deepcopy(value)
    value = value.detach()
    if value.ndim:
        value = value[:samples]
    value = value.cpu()
    return value.double() if value.is_floating_point() else value


def export_with_equivalence_check(
    pit_model: nn.Module,
    validation_inputs: Tensor | tuple[Any, ...],
    *,
    atol: float,
    rtol: float,
) -> tuple[nn.Module, ExportVerification]:
    if not hasattr(pit_model, "export"):
        raise TypeError("Expected a PLiNIO PIT model")
    state_before = {
        name: value.detach().clone() for name, value in pit_model.state_dict().items()
    }
    source_modes = _modes(pit_model)
    captures = _capture_batchnorm(pit_model)
    try:
        try:
            exported = pit_model.export(add_bn=True)  # type: ignore[attr-defined]
        except Exception as exc:
            raise ExportEquivalenceError(f"PLiNIO export failed: {exc}") from exc
        device, dtype = _device_dtype(pit_model)
        exported.to(device=device, dtype=dtype)
        _normalize_fx_annotations(exported)
        _copy_batchnorm(exported, captures)

        seed = getattr(pit_model, "seed", pit_model)
        source_seed_modes = _modes(seed)
        for name, module in exported.named_modules():
            if name in source_seed_modes:
                module.training = source_seed_modes[name]
        exported_modes = _modes(exported)
        remaining = [
            name
            for name, module in exported.named_modules()
            if module.__class__.__module__.startswith("plinio.methods.pit")
        ]
        if remaining:
            raise ExportEquivalenceError(
                "Export still contains PIT modules: " + ", ".join(remaining[:5])
            )

        args = _arguments(validation_inputs)
        pit_model.eval()
        exported.eval()
        with torch.inference_mode():
            runtime_source = pit_model(*args)
            runtime_export = exported(*args)
        if runtime_source.shape != runtime_export.shape:
            raise ExportEquivalenceError("Export changed the output shape")
        runtime_difference = (runtime_source - runtime_export).abs()
        runtime_max = float(runtime_difference.max().item())
        runtime_predictions = bool(
            torch.equal(runtime_source.argmax(1), runtime_export.argmax(1))
        )

        samples = min(4, int(runtime_source.shape[0]))
        reference_source = copy.deepcopy(pit_model).cpu().double().eval()
        reference_export = copy.deepcopy(exported).cpu().double().eval()
        reference_args = tuple(_cpu_double(argument, samples) for argument in args)
        with torch.inference_mode():
            source_logits = reference_source(*reference_args)
            export_logits = reference_export(*reference_args)
        absolute = (source_logits - export_logits).abs()
        max_absolute = float(absolute.max().item())
        mean_absolute = float(absolute.mean().item())
        predictions_equal = bool(
            torch.equal(source_logits.argmax(1), export_logits.argmax(1))
        )
        if not torch.allclose(source_logits, export_logits, atol=atol, rtol=rtol):
            raise ExportEquivalenceError(
                "PIT and exported logits are not equivalent on the CPU-FP64 "
                f"reference: max_abs={max_absolute:.6g}, mean_abs={mean_absolute:.6g}"
            )
        if not predictions_equal:
            raise ExportEquivalenceError("PIT export changed a validation prediction")
        verification = ExportVerification(
            batchnorm_layers_copied=len(captures),
            max_absolute_error=max_absolute,
            mean_absolute_error=mean_absolute,
            predictions_equal=predictions_equal,
            runtime_max_absolute_difference=runtime_max,
            runtime_predictions_equal=runtime_predictions,
            reference_samples=samples,
        )
        _restore_modes(exported, exported_modes)
        return exported, verification
    finally:
        _restore_modes(pit_model, source_modes)
        current = pit_model.state_dict()
        changed = [
            name
            for name, value in state_before.items()
            if name not in current
            or value.shape != current[name].shape
            or not torch.equal(value, current[name])
        ]
        if changed:
            raise ExportEquivalenceError(
                "PLiNIO export mutated the source PIT model: " + ", ".join(changed[:5])
            )


__all__ = ["ExportEquivalenceError", "ExportVerification", "export_with_equivalence_check"]
