"""Training loops for PIT, SAMP, and ASAM fine-tuning."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterable, Iterator, Sequence

import torch
from torch import Tensor, nn
from torch.nn.modules.batchnorm import _BatchNorm
from torch.optim import Optimizer

from .optimizers import SharpnessAwareOptimizer


@dataclass(frozen=True)
class Evaluation:
    loss: float
    accuracy_pct: float
    samples: int


@dataclass(frozen=True)
class WeightEpoch:
    clean_loss: float
    perturbed_loss: float
    samples: int


@dataclass(frozen=True)
class SearchEpoch:
    clean_train_loss: float
    perturbed_train_loss: float | None
    mask_task_loss: float
    regularization_loss: float
    mask_total_loss: float
    train_samples: int
    mask_samples: int


def _batchnorm_modules(model: nn.Module) -> list[_BatchNorm]:
    return [module for module in model.modules() if isinstance(module, _BatchNorm)]


def _snapshot_bn(model: nn.Module):
    return {
        module: (
            None if module.running_mean is None else module.running_mean.detach().clone(),
            None if module.running_var is None else module.running_var.detach().clone(),
            None
            if module.num_batches_tracked is None
            else module.num_batches_tracked.detach().clone(),
        )
        for module in _batchnorm_modules(model)
    }


@torch.no_grad()
def _restore_bn(snapshot) -> None:
    for module, (mean, variance, batches) in snapshot.items():
        if mean is not None and module.running_mean is not None:
            module.running_mean.copy_(mean)
        if variance is not None and module.running_var is not None:
            module.running_var.copy_(variance)
        if batches is not None and module.num_batches_tracked is not None:
            module.num_batches_tracked.copy_(batches)


@contextmanager
def preserve_batchnorm_buffers(model: nn.Module):
    """Keep train-mode batch statistics but undo persistent BN-buffer updates."""

    snapshot = _snapshot_bn(model)
    try:
        yield
    finally:
        _restore_bn(snapshot)


@contextmanager
def batchnorm_eval(model: nn.Module):
    """Use stored BN statistics for architecture-validation forwards."""

    states = [(module, module.training) for module in _batchnorm_modules(model)]
    try:
        for module, _ in states:
            module.eval()
        yield
    finally:
        for module, training in states:
            module.training = training


@contextmanager
def preserve_training_modes(model: nn.Module):
    states = [(module, module.training) for module in model.modules()]
    try:
        yield
    finally:
        for module, training in states:
            module.training = training


def _move(batch: Sequence[Any], device: torch.device | str) -> tuple[Tensor, Tensor]:
    if len(batch) < 2 or not isinstance(batch[0], Tensor) or not isinstance(batch[1], Tensor):
        raise TypeError("A loader must yield tensor (inputs, targets) pairs")
    return (
        batch[0].to(device, non_blocking=True),
        batch[1].to(device, non_blocking=True),
    )


def optimizer_parameters(optimizer: Optimizer) -> list[nn.Parameter]:
    seen: set[int] = set()
    result: list[nn.Parameter] = []
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            if id(parameter) not in seen:
                seen.add(id(parameter))
                result.append(parameter)
    return result


def _set_grad(parameters: Iterable[nn.Parameter], enabled: bool) -> None:
    for parameter in parameters:
        parameter.requires_grad_(enabled)


def _finite(name: str, value: Tensor) -> None:
    if value.numel() != 1 or not bool(torch.isfinite(value.detach()).item()):
        raise FloatingPointError(f"{name} is not a finite scalar")


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: Iterable[Sequence[Any]],
    criterion: nn.Module,
    device: torch.device | str,
    *,
    max_batches: int | None = None,
) -> Evaluation:
    """Evaluate without changing model modes or BatchNorm running state."""

    snapshot = _snapshot_bn(model)
    loss_sum = 0.0
    correct = 0
    samples = 0
    try:
        with preserve_training_modes(model):
            model.eval()
            for batch_index, batch in enumerate(loader):
                if max_batches is not None and batch_index >= max_batches:
                    break
                inputs, targets = _move(batch, device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                _finite("evaluation loss", loss)
                size = int(targets.shape[0])
                loss_sum += float(loss.item()) * size
                correct += int(outputs.argmax(dim=1).eq(targets).sum().item())
                samples += size
    finally:
        _restore_bn(snapshot)
    if samples == 0:
        raise ValueError("Evaluation loader is empty")
    return Evaluation(loss_sum / samples, 100.0 * correct / samples, samples)


def train_weight_sam_epoch(
    model: nn.Module,
    loader: Iterable[Sequence[Any]],
    optimizer: SharpnessAwareOptimizer,
    criterion: nn.Module,
    device: torch.device | str,
) -> WeightEpoch:
    model.train()
    clean_sum = 0.0
    perturbed_sum = 0.0
    samples = 0
    for batch in loader:
        inputs, targets = _move(batch, device)
        optimizer.zero_grad(set_to_none=True)
        clean_loss = criterion(model(inputs), targets)
        _finite("clean SAM loss", clean_loss)
        clean_loss.backward()
        optimizer.first_step(zero_grad=True)
        try:
            # use batch statistics while keeping the first pass's running stats
            with preserve_batchnorm_buffers(model):
                perturbed_loss = criterion(model(inputs), targets)
                _finite("perturbed SAM loss", perturbed_loss)
                perturbed_loss.backward()
            optimizer.second_step(zero_grad=True)
        except Exception:
            optimizer.abort_step(zero_grad=True)
            raise
        size = int(targets.shape[0])
        clean_sum += float(clean_loss.item()) * size
        perturbed_sum += float(perturbed_loss.item()) * size
        samples += size
    if optimizer.is_perturbed:
        optimizer.abort_step(zero_grad=True)
    if not samples:
        raise ValueError("Training loader is empty")
    return WeightEpoch(clean_sum / samples, perturbed_sum / samples, samples)


def _cycled(iterator: Iterator[Sequence[Any]], loader: Iterable[Sequence[Any]]):
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(loader)
        try:
            return next(iterator), iterator
        except StopIteration as exc:
            raise ValueError("Mask-validation loader is empty") from exc


def _mask_snapshot(parameters: Iterable[nn.Parameter], threshold: float = 0.5) -> list[Tensor]:
    return [parameter.detach().abs().gt(threshold).clone() for parameter in parameters]


def _mask_backward(
    model: nn.Module,
    inputs: Tensor,
    targets: Tensor,
    criterion: nn.Module,
    regularizer: Any,
    *,
    epoch: int,
    epochs: int,
) -> tuple[Tensor, Tensor, Tensor]:
    with batchnorm_eval(model):
        task = criterion(model(inputs), targets)
        regularization = regularizer(model, epoch=epoch, n_epochs=epochs)
        if not isinstance(regularization, Tensor):
            regularization = torch.as_tensor(regularization, device=task.device, dtype=task.dtype)
        else:
            regularization = regularization.to(device=task.device, dtype=task.dtype)
        total = task + regularization
        _finite("mask task loss", task)
        _finite("DUCCIO loss", regularization)
        _finite("mask total loss", total)
        total.backward()
    return task, regularization, total


def train_baseline_search_epoch(
    model: nn.Module,
    train_loader: Iterable[Sequence[Any]],
    mask_loader: Iterable[Sequence[Any]],
    network_optimizer: Optimizer,
    mask_optimizer: Optimizer,
    criterion: nn.Module,
    regularizer: Any,
    device: torch.device | str,
    *,
    epoch: int,
    epochs: int,
) -> SearchEpoch:
    model.train()
    net = optimizer_parameters(network_optimizer)
    masks = optimizer_parameters(mask_optimizer)
    validation_iterator = iter(mask_loader)
    clean_sum = mask_task_sum = reg_sum = total_sum = 0.0
    train_samples = mask_samples = 0
    try:
        for batch in train_loader:
            inputs, targets = _move(batch, device)
            _set_grad(masks, False)
            _set_grad(net, True)
            network_optimizer.zero_grad(set_to_none=True)
            clean_loss = criterion(model(inputs), targets)
            _finite("clean search loss", clean_loss)
            clean_loss.backward()
            network_optimizer.step()

            validation_batch, validation_iterator = _cycled(validation_iterator, mask_loader)
            validation_inputs, validation_targets = _move(validation_batch, device)
            _set_grad(net, False)
            _set_grad(masks, True)
            mask_optimizer.zero_grad(set_to_none=True)
            task, regularization, total = _mask_backward(
                model,
                validation_inputs,
                validation_targets,
                criterion,
                regularizer,
                epoch=epoch,
                epochs=epochs,
            )
            mask_optimizer.step()

            size = int(targets.shape[0])
            validation_size = int(validation_targets.shape[0])
            clean_sum += float(clean_loss.item()) * size
            mask_task_sum += float(task.item()) * validation_size
            reg_sum += float(regularization.item()) * validation_size
            total_sum += float(total.item()) * validation_size
            train_samples += size
            mask_samples += validation_size
    finally:
        _set_grad(net, True)
        _set_grad(masks, True)
    if not train_samples or not mask_samples:
        raise ValueError("Search loader is empty")
    return SearchEpoch(
        clean_sum / train_samples,
        None,
        mask_task_sum / mask_samples,
        reg_sum / mask_samples,
        total_sum / mask_samples,
        train_samples,
        mask_samples,
    )


def train_sam_search_epoch(
    model: nn.Module,
    train_loader: Iterable[Sequence[Any]],
    mask_loader: Iterable[Sequence[Any]],
    network_optimizer: SharpnessAwareOptimizer,
    mask_optimizer: Optimizer,
    criterion: nn.Module,
    regularizer: Any,
    device: torch.device | str,
    *,
    epoch: int,
    epochs: int,
) -> SearchEpoch:
    """Search with masks fixed throughout each complete SAM weight pair.

    The mask objective is backpropagated at the perturbed weights.
    Apply its gradients after SAM restores and updates the weights.
    """

    model.train()
    net = optimizer_parameters(network_optimizer)
    masks = optimizer_parameters(mask_optimizer)
    validation_iterator = iter(mask_loader)
    clean_sum = perturbed_sum = mask_task_sum = reg_sum = total_sum = 0.0
    train_samples = mask_samples = 0
    try:
        for batch in train_loader:
            inputs, targets = _move(batch, device)
            validation_batch, validation_iterator = _cycled(validation_iterator, mask_loader)
            validation_inputs, validation_targets = _move(validation_batch, device)

            _set_grad(masks, False)
            _set_grad(net, True)
            hard_masks = _mask_snapshot(masks)
            network_optimizer.zero_grad(set_to_none=True)
            clean_loss = criterion(model(inputs), targets)
            _finite("clean search SAM loss", clean_loss)
            clean_loss.backward()
            network_optimizer.first_step(zero_grad=True)
            _set_grad(net, False)
            _set_grad(masks, True)
            mask_optimizer.zero_grad(set_to_none=True)
            task, regularization, total = _mask_backward(
                model,
                validation_inputs,
                validation_targets,
                criterion,
                regularizer,
                epoch=epoch,
                epochs=epochs,
            )
            # keep staged mask gradients while freezing masks for the second weight pass
            _set_grad(masks, False)
            _set_grad(net, True)
            if any(
                not torch.equal(before, after)
                for before, after in zip(hard_masks, _mask_snapshot(masks))
            ):
                raise RuntimeError("PIT masks changed inside the SAM pair")
            with preserve_batchnorm_buffers(model):
                perturbed_loss = criterion(model(inputs), targets)
                _finite("perturbed search SAM loss", perturbed_loss)
                perturbed_loss.backward()
            network_optimizer.second_step(zero_grad=True)
            _set_grad(masks, True)
            mask_optimizer.step()

            size = int(targets.shape[0])
            validation_size = int(validation_targets.shape[0])
            clean_sum += float(clean_loss.item()) * size
            perturbed_sum += float(perturbed_loss.item()) * size
            mask_task_sum += float(task.item()) * validation_size
            reg_sum += float(regularization.item()) * validation_size
            total_sum += float(total.item()) * validation_size
            train_samples += size
            mask_samples += validation_size
    finally:
        network_optimizer.abort_step(zero_grad=True)
        _set_grad(net, True)
        _set_grad(masks, True)
    if not train_samples or not mask_samples:
        raise ValueError("Search loader is empty")
    return SearchEpoch(
        clean_sum / train_samples,
        perturbed_sum / train_samples,
        mask_task_sum / mask_samples,
        reg_sum / mask_samples,
        total_sum / mask_samples,
        train_samples,
        mask_samples,
    )


__all__ = [
    "Evaluation",
    "SearchEpoch",
    "WeightEpoch",
    "batchnorm_eval",
    "evaluate",
    "preserve_batchnorm_buffers",
    "train_baseline_search_epoch",
    "train_sam_search_epoch",
    "train_weight_sam_epoch",
]
