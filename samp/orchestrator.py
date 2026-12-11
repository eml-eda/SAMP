"""runs SAMP or ordinary PIT, then ASAM fine-tuning and MRFI evaluation"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import platform
from typing import Any, Sequence

import torch
from torch import nn

from .config import ExperimentConfig, PAPER_MODELS, paper_config, paper_grid
from .data import build_dataloaders, shutdown_dataloaders
from .fault_injection import run_fault_injection
from .finetune import run_finetuning
from .hessian import compute_hessian
from .models import build_model, load_pretrained_checkpoint
from .pruning import run_pruning
from .runtime import set_seed, write_json
from .training import evaluate


def _loaders(config: ExperimentConfig, batch_size: int, *, loader_seed: int):
    return build_dataloaders(
        config.dataset,
        batch_size=batch_size,
        validation_fraction=config.validation_fraction,
        data_root=Path(config.data_root).expanduser(),
        split_seed=config.split_seed,
        loader_seed=loader_seed,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        download=config.download,
    )


def _save_full_model(model: nn.Module, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    original_device = next(model.parameters()).device
    try:
        torch.save(model.cpu(), temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
        model.to(original_device)
    return path


def run_configuration(config: ExperimentConfig) -> dict[str, Any]:
    config.validate()
    device = torch.device(config.resolved_device)
    set_seed(config.search_seed, allow_tf32=config.allow_tf32, deterministic=config.deterministic)
    base_model = build_model(config.dataset, config.model_name)
    checkpoint = load_pretrained_checkpoint(
        base_model, config.resolved_pretrained_checkpoint, model_name=config.model_name
    )
    instance = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run_dir = config.output_dir / "runs" / config.run_name() / instance
    run_dir.mkdir(parents=True, exist_ok=False)
    write_json(run_dir / "config.json", config.to_dict())

    def log(values: dict[str, Any]) -> None:
        with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(values, allow_nan=False) + "\n")

    print(f"[SAMP] {config.run_name()} | {device}", flush=True)
    criterion = nn.CrossEntropyLoss()
    prune_loaders = _loaders(config, config.prune_batch_size, loader_seed=config.search_seed)
    try:
        pruning = run_pruning(
            base_model,
            prune_loaders.train,
            prune_loaders.mask_validation,
            criterion,
            device,
            config,
            log=log,
        )
    finally:
        shutdown_dataloaders(prune_loaders)
        del prune_loaders
    pruned_path = _save_full_model(pruning.model, run_dir / "checkpoints" / "pruned_exported_model.pth")

    set_seed(config.finetune_seed, allow_tf32=config.allow_tf32, deterministic=config.deterministic)
    finetune_loaders = _loaders(config, config.finetune_batch_size, loader_seed=config.finetune_seed)
    try:
        finetuning = run_finetuning(
            pruning.model,
            finetune_loaders.train,
            finetune_loaders.finetune_validation,
            criterion,
            device,
            config,
            log=log,
        )
        finetuned_path = _save_full_model(
            finetuning.model, run_dir / "checkpoints" / "finetuned_model.pth"
        )
        hessian = None
        if config.hessian_enabled:
            print("[Hessian] estimating dominant eigenvalue and trace", flush=True)
            hessian = compute_hessian(
                finetuning.model, finetune_loaders.finetune_validation, device, seed=config.fi_seed + 99
            )
        final_test = evaluate(finetuning.model, finetune_loaders.test, criterion, device)
    finally:
        shutdown_dataloaders(finetune_loaders)
        del finetune_loaders
    log({
        "finetune/epoch": finetuning.epochs_ran,
        "finetune/final_test_loss": final_test.loss,
        "finetune/final_test_accuracy": final_test.accuracy_pct,
    })
    print(f"[final test] accuracy {final_test.accuracy_pct:.2f}%", flush=True)

    set_seed(config.fi_seed, allow_tf32=config.allow_tf32, deterministic=config.deterministic)
    fault_loaders = _loaders(config, config.fi_batch_size, loader_seed=config.fi_seed)
    try:
        fault = run_fault_injection(finetuning.model, fault_loaders.test, device, config, log=log)
    finally:
        shutdown_dataloaders(fault_loaders)

    summary = {
        "run_name": config.run_name(),
        "config": config.to_dict(),
        "checkpoint": checkpoint,
        "environment": {
            "python": platform.python_version(),
            "packages": {name: version(name) for name in ("torch", "torchvision", "plinio", "MRFI")},
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        },
        "pruning": pruning.summary(),
        "finetuning": {
            "best_epoch": finetuning.best_epoch,
            "epochs_ran": finetuning.epochs_ran,
            "best_validation": asdict(finetuning.best_validation),
        },
        "final_test": asdict(final_test),
        "hessian": hessian,
        "fault_injection": {"fault_evaluation": fault},
        "artifacts": {
            "pruned_model": str(pruned_path.relative_to(run_dir)),
            "finetuned_model": str(finetuned_path.relative_to(run_dir)),
        },
    }
    write_json(run_dir / "summary.json", summary)
    print(f"[complete] {run_dir / 'summary.json'}", flush=True)
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m samp", description=__doc__)
    parser.add_argument("--dataset", choices=PAPER_MODELS, help="default: gtsrb")
    parser.add_argument("--method", choices=("pit", "samp"), help="default: samp")
    parser.add_argument("--sparsity", type=float, help="target fraction of PIT parameters removed, default: 0.75")
    parser.add_argument("--rho", type=float, help="SAMP search radius, default: 0.10")
    parser.add_argument("--stopping", choices=("full-budget", "target-stopped"), help="default: full-budget")
    parser.add_argument("--search-seed", type=int, help="default: 42")
    parser.add_argument("--paper-grid", action="store_true", help="run all 162 paper settings")
    parser.add_argument(
        "--hessian", dest="hessian_enabled", action="store_true", default=None,
        help="estimate curvature on the final FP32 checkpoint",
    )
    parser.add_argument("--device", help="auto, cpu, cuda, or a CUDA device such as cuda:0")
    parser.add_argument("--workers", dest="num_workers", type=int)
    parser.add_argument("--checkpoint", dest="pretrained_checkpoint")
    parser.add_argument("--data-root")
    parser.add_argument("--output-root")
    parser.add_argument("--no-download", dest="download", action="store_false", default=None)
    parser.add_argument("--prune-epochs", type=int)
    parser.add_argument("--finetune-epochs", type=int)
    parser.add_argument("--campaigns", dest="fi_num_campaigns", type=int, help="per fault rate")
    parser.add_argument("--fault-samples", dest="fi_batch_size", type=int)
    args = parser.parse_args(argv)

    selectors = (args.dataset, args.method, args.sparsity, args.rho, args.stopping, args.search_seed)
    if args.paper_grid and any(value is not None for value in (*selectors, args.pretrained_checkpoint)):
        parser.error("--paper-grid supplies all datasets, checkpoints, and search settings")
    if args.method == "pit" and args.rho is not None:
        parser.error("--rho is the SAMP search radius and requires --method samp")
    if args.paper_grid:
        configs = paper_grid()
    else:
        configs = [paper_config(
            dataset=args.dataset or "gtsrb",
            method=args.method or "samp",
            sparsity=0.75 if args.sparsity is None else args.sparsity,
            rho=0.10 if args.rho is None else args.rho,
            target_stopped=args.stopping == "target-stopped",
            search_seed=42 if args.search_seed is None else args.search_seed,
        )]
    overrides = {
        field: getattr(args, field)
        for field in (
            "hessian_enabled", "device", "num_workers", "pretrained_checkpoint",
            "data_root", "output_root", "download", "prune_epochs", "finetune_epochs",
            "fi_num_campaigns", "fi_batch_size",
        )
        if getattr(args, field) is not None
    }
    configs = [replace(config, **overrides) for config in configs]
    try:
        for config in configs:
            config.validate()
    except ValueError as exc:
        parser.error(str(exc))
    for config in configs:
        run_configuration(config)


if __name__ == "__main__":
    main()
