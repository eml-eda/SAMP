"""Common final-training stage for every selected architecture."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Sequence

import torch
from torch import nn

from .config import ExperimentConfig
from .data import require_split
from .optimizers import SharpnessAwareOptimizer, build_weight_optimizer
from .runtime import PhaseProgress
from .training import (
    Evaluation,
    evaluate,
    train_weight_sam_epoch,
)


@dataclass(frozen=True)
class FinetuneResult:
    model: nn.Module
    best_epoch: int
    best_validation: Evaluation
    epochs_ran: int


def run_finetuning(
    model: nn.Module,
    train_loader: Iterable[Sequence[Any]],
    validation_loader: Iterable[Sequence[Any]],
    criterion: nn.Module,
    device: torch.device | str,
    config: ExperimentConfig,
    *,
    log: Callable[[dict[str, Any]], None] | None = None,
) -> FinetuneResult:
    require_split(train_loader, "train", "fine-tuning")
    require_split(validation_loader, "finetune_validation", "fine-tuning selection")
    model = model.to(device)

    optimizer = build_weight_optimizer(
        model.parameters(),
        method="asam",
        learning_rate=config.finetune_lr,
        rho=config.finetune_rho_asam,
        momentum=config.finetune_momentum,
        weight_decay=config.finetune_weight_decay,
    )
    if not isinstance(optimizer, SharpnessAwareOptimizer):
        raise TypeError("Fine-tuning requires an ASAM optimizer")
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer.base_optimizer, T_max=config.finetune_epochs
    )
    best_loss = float("inf")
    best_epoch = 0
    best_validation: Evaluation | None = None
    best_state = copy.deepcopy(model.state_dict())
    stale = 0
    progress = PhaseProgress("finetuning", config.finetune_epochs, "epochs")
    progress.start("method=ASAM")
    epochs_ran = 0
    for epoch in range(1, config.finetune_epochs + 1):
        training = train_weight_sam_epoch(
            model, train_loader, optimizer, criterion, device
        )
        validation = evaluate(model, validation_loader, criterion, device)
        if log is not None:
            log({
                "finetune/epoch": epoch,
                "finetune/train_loss": training.clean_loss,
                "finetune/perturbed_loss": training.perturbed_loss,
                "finetune/val_loss": validation.loss,
                "finetune/val_accuracy": validation.accuracy_pct,
                "finetune/learning_rate": optimizer.param_groups[0]["lr"],
            })
        scheduler.step()
        epochs_ran = epoch
        if validation.loss < best_loss:
            best_loss = validation.loss
            best_epoch = epoch
            best_validation = validation
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        progress.update(epoch)
        if stale >= config.finetune_patience:
            print(
                f"[finetuning] early stopping at epoch {epoch}; restoring epoch {best_epoch}",
                flush=True,
            )
            break
    if best_validation is None:
        raise RuntimeError("Fine-tuning produced no validation result")
    model.load_state_dict(best_state)
    return FinetuneResult(model, best_epoch, best_validation, epochs_ran)


__all__ = ["FinetuneResult", "run_finetuning"]
