"""PIT pruning stage with post-search threshold sweep"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable, Iterable, Sequence

import torch
from torch import nn

from plinio.cost import params as parameter_cost
from plinio.methods import PIT
from plinio.regularizers.duccio import DUCCIO

from .config import ExperimentConfig
from .data import require_split
from .export import ExportVerification, export_with_equivalence_check
from .models import faultable_weight_count, parameter_count
from .optimizers import SharpnessAwareOptimizer, build_weight_optimizer
from .runtime import PhaseProgress
from .threshold_sweep import (
    ThresholdSweepResult,
    normalize_trainable_feature_mask_scale,
    sweep_pit_threshold,
)
from .training import (
    Evaluation,
    SearchEpoch,
    evaluate,
    train_baseline_search_epoch,
    train_sam_search_epoch,
)


@dataclass(frozen=True)
class PruningResult:
    model: nn.Module
    initial_pit_cost: float
    target_pit_cost: float
    search_cost_at_default_threshold: float
    search_sparsity_at_stop: float
    search_epochs_ran: int
    duccio_task_loss_reference: float
    search_target_met_at_stop: bool
    stopped_early_at_target: bool
    selected_pit_cost: float
    selected_threshold: float
    mask_rescale_factor: float
    achieved_pit_sparsity: float
    initial_parameter_count: int
    exported_parameter_count: int
    initial_faultable_weights: int
    exported_faultable_weights: int
    threshold_sweep: ThresholdSweepResult
    export_verification: ExportVerification
    post_sweep_validation: Evaluation
    last_epoch: SearchEpoch

    def summary(self) -> dict[str, Any]:
        return {
            "initial_pit_cost": self.initial_pit_cost,
            "target_pit_cost": self.target_pit_cost,
            "search_cost_at_default_threshold": self.search_cost_at_default_threshold,
            "search_sparsity_at_stop": self.search_sparsity_at_stop,
            "search_epochs_ran": self.search_epochs_ran,
            "search_target_met_at_stop": self.search_target_met_at_stop,
            "duccio_task_loss_reference": self.duccio_task_loss_reference,
            "stopped_early_at_target": self.stopped_early_at_target,
            "selected_pit_cost": self.selected_pit_cost,
            "selected_threshold": self.selected_threshold,
            "mask_rescale_factor": self.mask_rescale_factor,
            "achieved_pit_sparsity": self.achieved_pit_sparsity,
            "initial_parameter_count": self.initial_parameter_count,
            "exported_parameter_count": self.exported_parameter_count,
            "all_parameter_sparsity": 1.0
            - self.exported_parameter_count / self.initial_parameter_count,
            "initial_faultable_weights": self.initial_faultable_weights,
            "exported_faultable_weights": self.exported_faultable_weights,
            "faultable_weight_sparsity": 1.0
            - self.exported_faultable_weights / self.initial_faultable_weights,
            "threshold_sweep": self.threshold_sweep.to_metrics(),
            "export_verification": asdict(self.export_verification),
            "post_sweep_validation": asdict(self.post_sweep_validation),
            "last_epoch": asdict(self.last_epoch),
        }


def _unique_trainable(parameters: Iterable[nn.Parameter]) -> list[nn.Parameter]:
    result: list[nn.Parameter] = []
    seen: set[int] = set()
    for parameter in parameters:
        if parameter.requires_grad and id(parameter) not in seen:
            seen.add(id(parameter))
            result.append(parameter)
    return result


def _hard_pit_cost(model: nn.Module, cost_name: str = "params") -> float:
    """read the cost of the current thresholded architecture"""

    had_discrete_cost = hasattr(model, "discrete_cost")
    original_discrete_cost = getattr(model, "discrete_cost", None)
    try:
        if had_discrete_cost:
            model.discrete_cost = True  # type: ignore[attr-defined]
        with torch.no_grad():
            return float(model.get_cost(cost_name).detach().item())  # type: ignore[attr-defined]
    finally:
        if had_discrete_cost:
            model.discrete_cost = original_discrete_cost  # type: ignore[attr-defined]


def run_pruning(
    base_model: nn.Module,
    train_loader: Iterable[Sequence[Any]],
    mask_validation_loader: Iterable[Sequence[Any]],
    criterion: nn.Module,
    device: torch.device | str,
    config: ExperimentConfig,
    *,
    log: Callable[[dict[str, Any]], None] | None = None,
) -> PruningResult:
    """Search and export without accepting a test loader at all."""

    config.validate()
    require_split(train_loader, "train", "pruning weight updates")
    require_split(mask_validation_loader, "mask_validation", "PIT mask updates")
    device = torch.device(device)
    initial_parameters = parameter_count(base_model)
    initial_faultable = faultable_weight_count(base_model)

    pit_model = PIT(
        base_model,
        input_shape=(3, 32, 32),
        cost={"params": parameter_cost},
        discrete_cost=True,
    ).to(device)
    masks = _unique_trainable(pit_model.nas_parameters())
    network = _unique_trainable(pit_model.net_parameters())
    if not masks or not network:
        raise RuntimeError("PIT exposed no trainable architecture or network parameters")
    if {id(parameter) for parameter in masks} & {id(parameter) for parameter in network}:
        raise RuntimeError("PIT architecture and network parameter sets overlap")

    initial_cost = _hard_pit_cost(pit_model)
    target_cost = initial_cost * (1.0 - config.target_sparsity)
    initial_validation = evaluate(
        pit_model, mask_validation_loader, criterion, device
    )
    duccio_task_loss_reference = (
        initial_validation.loss
        if config.duccio_task_loss_reference is None
        else float(config.duccio_task_loss_reference)
        )
    # penalize only the parameter cost above the budget
    regularizer = DUCCIO(
        targets={"params": target_cost}, task_loss=duccio_task_loss_reference
    )
    mask_optimizer = torch.optim.Adam(
        masks, lr=config.mask_lr, betas=(0.1, 0.999), weight_decay=0.0
    )
    network_optimizer = build_weight_optimizer(
        network,
        method="sgd" if config.pruning_method == "pit" else "sam",
        learning_rate=config.prune_lr,
        rho=config.prune_rho_sam,
        momentum=config.prune_momentum,
        weight_decay=config.prune_weight_decay,
    )

    if log is not None:
        log({
            "prune/epoch": 0,
            "prune/params": initial_cost,
            "prune/sparsity": 0.0,
            "prune/val_loss": initial_validation.loss,
            "prune/val_accuracy": initial_validation.accuracy_pct,
        })
    progress = PhaseProgress("pruning", config.prune_epochs, "epochs")
    progress.start(
        f"method={config.pruning_method}, target sparsity={config.target_sparsity:g}"
    )
    stopped_early_at_target = False
    for epoch in range(1, config.prune_epochs + 1):
        if config.pruning_method == "pit":
            last = train_baseline_search_epoch(
                pit_model,
                train_loader,
                mask_validation_loader,
                network_optimizer,
                mask_optimizer,
                criterion,
                regularizer,
                device,
                epoch=epoch,
                epochs=config.prune_epochs,
            )
        else:
            if not isinstance(network_optimizer, SharpnessAwareOptimizer):
                raise TypeError("SAMP search requires a SAM optimizer")
            last = train_sam_search_epoch(
                pit_model,
                train_loader,
                mask_validation_loader,
                network_optimizer,
                mask_optimizer,
                criterion,
                regularizer,
                device,
                epoch=epoch,
                epochs=config.prune_epochs,
            )

        # check the budget after a full epoch at the search threshold
        current_cost = _hard_pit_cost(pit_model)
        current_sparsity = 1.0 - current_cost / initial_cost
        search_target_met_at_stop = current_cost <= target_cost
        stop_at_target = (
            config.stop_pruning_when_target_met and search_target_met_at_stop
        )
        values: dict[str, float | int] = {
            "prune/epoch": epoch,
            "prune/train_loss": last.clean_train_loss,
            "prune/mask_task_loss": last.mask_task_loss,
            "prune/regularization_loss": last.regularization_loss,
            "prune/params": current_cost,
            "prune/sparsity": current_sparsity,
        }
        if last.perturbed_train_loss is not None:
            values["prune/perturbed_loss"] = last.perturbed_train_loss
        if (
            epoch % config.prune_validation_interval == 0
            or epoch == config.prune_epochs
            or stop_at_target
        ):
            validation = evaluate(
                pit_model, mask_validation_loader, criterion, device
            )
            values["prune/val_loss"] = validation.loss
            values["prune/val_accuracy"] = validation.accuracy_pct
        if log is not None:
            log(values)
        progress.update(
            epoch,
            "target met; ending pruning"
            if stop_at_target
            else "",
        )
        if stop_at_target:
            stopped_early_at_target = epoch < config.prune_epochs
            print(
                "[pruning] target sparsity reached at epoch "
                f"{epoch}: {100.0 * current_sparsity:.2f}% >= "
                f"{100.0 * config.target_sparsity:.2f}%",
                flush=True,
            )
            break

    search_cost = _hard_pit_cost(pit_model)
    search_sparsity = 1.0 - search_cost / initial_cost
    print("[pruning] sweeping the global PIT threshold for the closest reachable size", flush=True)
    mask_rescale_factor = normalize_trainable_feature_mask_scale(pit_model)
    sweep = sweep_pit_threshold(
        pit_model,
        target_sparsity=config.target_sparsity,
        initial_cost=initial_cost,
        cost_name="params",
    )
    selected_cost = sweep.achieved_cost
    selected_threshold = sweep.threshold

    calibrated_validation = evaluate(
        pit_model, mask_validation_loader, criterion, device
    )
    print(
        "[pruning] threshold selected: "
        f"{selected_threshold:.6g} | target cost {target_cost:.0f} | "
        f"achieved cost {selected_cost:.0f} | "
        f"sparsity {100.0 * (1.0 - selected_cost / initial_cost):.2f}%",
        flush=True,
    )

    validation_batch = next(iter(mask_validation_loader))[0]
    validation_inputs = validation_batch[: min(32, len(validation_batch))].to(
        device, non_blocking=True
    )
    exported, verification = export_with_equivalence_check(
        pit_model,
        validation_inputs,
        atol=config.export_atol,
        rtol=config.export_rtol,
    )
    exported = exported.to(device)
    exported_parameters = parameter_count(exported)
    exported_faultable = faultable_weight_count(exported)
    final_model_sparsity = 1.0 - exported_parameters / initial_parameters
    if log is not None:
        log({
            "prune/epoch": epoch,
            "prune/final_model_sparsity": final_model_sparsity,
        })
    print(
        f"[pruning] export verified | parameters {exported_parameters:,} | "
        f"final model sparsity {100.0 * final_model_sparsity:.2f}% | "
        f"max FP64 logit error {verification.max_absolute_error:.3e}",
        flush=True,
    )
    return PruningResult(
        model=exported,
        initial_pit_cost=initial_cost,
        target_pit_cost=target_cost,
        search_cost_at_default_threshold=search_cost,
        duccio_task_loss_reference=duccio_task_loss_reference,
        search_sparsity_at_stop=search_sparsity,
        search_epochs_ran=epoch,
        search_target_met_at_stop=search_target_met_at_stop,
        stopped_early_at_target=stopped_early_at_target,
        selected_pit_cost=selected_cost,
        selected_threshold=selected_threshold,
        mask_rescale_factor=mask_rescale_factor,
        achieved_pit_sparsity=1.0 - selected_cost / initial_cost,
        initial_parameter_count=initial_parameters,
        exported_parameter_count=exported_parameters,
        initial_faultable_weights=initial_faultable,
        exported_faultable_weights=exported_faultable,
        threshold_sweep=sweep,
        export_verification=verification,
        post_sweep_validation=calibrated_validation,
        last_epoch=last,
    )


__all__ = ["PruningResult", "run_pruning"]
