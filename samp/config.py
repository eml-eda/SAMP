"""Settings for SAMP and the paper's ordinary PIT control."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product
import math
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
PAPER_MODELS = {"cifar10": "resnet20", "cifar100": "resnet18", "gtsrb": "resnet20"}
PAPER_SPARSITIES = (0.25, 0.50, 0.75)
PAPER_SEARCH_SEEDS = (42, 53, 64)
PAPER_METHODS = (("pit", 0.0), ("samp", 0.05), ("samp", 0.10))
_DATASET_CLASSES = {"cifar10": 10, "cifar100": 100, "gtsrb": 43}


@dataclass(frozen=True)
class ExperimentConfig:
    dataset: str = "gtsrb"
    model_name: str = "resnet20"
    pretrained_checkpoint: str | None = None
    split_seed: int = 42
    search_seed: int = 42
    finetune_seed: int = 42
    validation_fraction: float = 0.10  # fraction for each validation split

    pruning_method: str = "samp"
    target_sparsity: float = 0.75
    stop_pruning_when_target_met: bool = False
    prune_epochs: int = 250
    prune_batch_size: int = 1000
    prune_lr: float = 1.0e-3
    mask_lr: float = 5.0e-4
    prune_rho_sam: float = 0.10
    prune_momentum: float = 0.9
    prune_weight_decay: float = 5.0e-4
    prune_validation_interval: int = 5
    duccio_task_loss_reference: float | None = None
    export_atol: float = 1.0e-4
    export_rtol: float = 1.0e-4

    finetune_epochs: int = 100
    finetune_batch_size: int = 512
    finetune_lr: float = 1.0e-3
    finetune_rho_asam: float = 0.30
    finetune_patience: int = 15
    finetune_momentum: float = 0.9
    finetune_weight_decay: float = 5.0e-4

    fi_word_event_rates: tuple[float, ...] = (1e-4, 5e-4, 1e-3, 5e-3)
    fi_num_campaigns: int = 2000
    fi_batch_size: int = 2500
    fi_seed: int = 700_000
    hessian_enabled: bool = False

    num_workers: int = 2
    pin_memory: bool = True
    allow_tf32: bool = True
    deterministic: bool = True
    device: str = "auto"
    download: bool = True
    data_root: str = str(REPOSITORY_ROOT / "data")
    output_root: str = str(REPOSITORY_ROOT / "outputs")

    def validate(self) -> None:
        num_classes(self.dataset)
        if self.model_name not in {"resnet18", "resnet20"}:
            raise ValueError(f"Unsupported model: {self.model_name}")
        if self.pruning_method not in {"pit", "samp"}:
            raise ValueError("pruning_method must be pit or samp")
        if not 0.0 < self.target_sparsity < 1.0:
            raise ValueError("target_sparsity must lie in (0, 1)")
        if not 0.0 < self.validation_fraction < 0.5:
            raise ValueError("validation_fraction must lie in (0, 0.5)")
        for field in (
            "prune_epochs", "prune_batch_size", "prune_validation_interval",
            "finetune_epochs", "finetune_batch_size", "finetune_patience",
            "fi_num_campaigns", "fi_batch_size",
        ):
            value = getattr(self, field)
            if type(value) is not int or value < 1:
                raise ValueError(f"{field} must be a positive integer")
        for field in ("num_workers", "split_seed", "search_seed", "finetune_seed", "fi_seed"):
            value = getattr(self, field)
            if type(value) is not int or value < 0:
                raise ValueError(f"{field} must be a non-negative integer")
        for field in ("prune_lr", "mask_lr", "finetune_lr"):
            value = getattr(self, field)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{field} must be finite and positive")
        for field in ("prune_rho_sam", "finetune_rho_asam", "export_atol", "export_rtol"):
            value = getattr(self, field)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{field} must be finite and non-negative")
        if self.duccio_task_loss_reference is not None and (
            not math.isfinite(self.duccio_task_loss_reference)
            or self.duccio_task_loss_reference <= 0.0
        ):
            raise ValueError("duccio_task_loss_reference must be finite and positive")
        if not self.fi_word_event_rates:
            raise ValueError("fi_word_event_rates cannot be empty")
        if any(not 0.0 <= rate < 0.1 for rate in self.fi_word_event_rates):
            raise ValueError("MRFI word-event rates must lie in [0, 0.1)")
        if len(set(self.fi_word_event_rates)) != len(self.fi_word_event_rates):
            raise ValueError("fi_word_event_rates cannot contain duplicates")

    @property
    def resolved_device(self) -> str:
        if self.device != "auto":
            return self.device
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"

    @property
    def resolved_pretrained_checkpoint(self) -> Path:
        if self.pretrained_checkpoint:
            return Path(self.pretrained_checkpoint).expanduser().resolve()
        model = {"resnet18": "ResNet18", "resnet20": "ResNet20"}[self.model_name]
        return REPOSITORY_ROOT / "checkpoints" / f"{model}_{self.dataset.upper()}.pth"

    @property
    def output_dir(self) -> Path:
        return Path(self.output_root).expanduser().resolve()

    def run_name(self) -> str:
        method = "pit" if self.pruning_method == "pit" else f"samp_rho{self.prune_rho_sam:g}"
        stopping = "target-stopped" if self.stop_pruning_when_target_met else "full-budget"
        return (
            f"{self.dataset}_{self.model_name}_{method}_sp{self.target_sparsity:g}"
            f"_{stopping}_seed{self.search_seed}"
        )

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["resolved_device"] = self.resolved_device
        result["resolved_pretrained_checkpoint"] = str(self.resolved_pretrained_checkpoint)
        return result


def paper_config(
    *,
    dataset: str = "gtsrb",
    method: str = "samp",
    sparsity: float = 0.75,
    rho: float = 0.10,
    target_stopped: bool = False,
    search_seed: int = 42,
) -> ExperimentConfig:
    """Resolve a paper setting, including the recorded CIFAR-100 overrides."""

    task_loss_reference = None
    workers = 2
    if dataset == "cifar100":
        if sparsity == 0.75:
            task_loss_reference = 1.0
        if target_stopped:
            if method == "samp" and rho == 0.10:
                workers = 0
        elif sparsity == 0.75 or (sparsity == 0.50 and method == "samp"):
            workers = 0
    return ExperimentConfig(
        dataset=dataset,
        model_name=PAPER_MODELS[dataset],
        search_seed=search_seed,
        pruning_method=method,
        target_sparsity=sparsity,
        stop_pruning_when_target_met=target_stopped,
        prune_rho_sam=rho if method == "samp" else 0.0,
        duccio_task_loss_reference=task_loss_reference,
        num_workers=workers,
    )


def paper_grid() -> list[ExperimentConfig]:
    return [
        paper_config(
            dataset=dataset,
            method=method,
            rho=rho,
            sparsity=sparsity,
            target_stopped=target_stopped,
            search_seed=seed,
        )
        for dataset, (method, rho), sparsity, target_stopped, seed in product(
            PAPER_MODELS, PAPER_METHODS, PAPER_SPARSITIES, (False, True), PAPER_SEARCH_SEEDS
        )
    ]


def num_classes(dataset: str) -> int:
    try:
        return _DATASET_CLASSES[dataset]
    except KeyError as exc:
        raise ValueError(f"Unsupported dataset: {dataset}") from exc
