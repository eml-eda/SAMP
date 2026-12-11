"""MRFI weight-only INT8 fault injection with stable campaign seeds"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
import copy
import hashlib
import math
import random
from typing import Any, Callable, Iterable, Sequence

from mrfi import EasyConfig, MRFI, add_function
from mrfi.selector import RandomPositionByRate
import numpy as np
import torch
from torch import Tensor, nn

from .config import ExperimentConfig
from .data import require_split
from .runtime import PhaseProgress


@contextmanager
def _preserve_rng_state():
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.random.set_rng_state(torch_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)


def _campaign_seed(base_seed: int, rate: float, campaign: int) -> int:
    """derive a stable independent seed"""

    rate_bytes = float(rate).hex().encode("ascii")
    # keep the V3 hash tag to reproduce historical campaign seeds
    digest = hashlib.blake2b(rate_bytes, digest_size=8, person=b"V3-FI-rate").digest()
    return (base_seed + int.from_bytes(digest, "little") + campaign) % (2**63 - 1)


def _seed_fault_rng(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def _forward(model: Any, inputs: Tensor) -> Tensor:
    with torch.inference_mode():
        return model(inputs)


def _accuracy(logits: Tensor, labels: Tensor) -> float:
    return float(logits.argmax(1).eq(labels).float().mean().item())


def _summary(values: Sequence[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    mean = float(array.mean())
    std = float(array.std(ddof=1)) if len(array) > 1 else 0.0
    half_width = 1.96 * std / math.sqrt(len(array))
    return {
        "mean": mean,
        "std": std,
        "ci95_low": mean - half_width,
        "ci95_high": mean + half_width,
    }


def _cpu_positions(shape: torch.Size, rate: float, poisson: bool):
    return torch.as_tensor(RandomPositionByRate(shape, rate=rate, poisson=poisson)).cpu()


def _mrfi_config(rate: float, selector: str) -> EasyConfig:
    return EasyConfig({
        "faultinject": [
            {
                "type": "weight",
                "enabled": True,
                "module_type": ["Conv2d", "Linear"],
                "selector": {"method": selector, "poisson": True, "rate": float(rate)},
                "error_mode": {"method": "IntRandomBitFlip", "bit_width": 8},
                "quantization": {
                    "method": "SymmericQuantization",
                    "dynamic_range": "auto",
                    "bit_width": 8,
                },
            }
        ]
    })


def _evaluate_campaigns(
    model: nn.Module,
    inputs: Tensor,
    labels: Tensor,
    config: ExperimentConfig,
    selector: str,
    log: Callable[[dict[str, Any]], None] | None,
) -> dict[str, Any]:
    clean = copy.deepcopy(model).to(inputs.device).eval()
    fp32_logits = _forward(clean, inputs)
    quantized_golden: Tensor | None = None
    rates: dict[str, Any] = {}
    total = len(config.fi_word_event_rates) * config.fi_num_campaigns
    progress = PhaseProgress("fault injection", total, "campaigns")
    progress.start("MRFI weight-only INT8 simulation")

    for rate_index, rate in enumerate(config.fi_word_event_rates):
        fi_model = MRFI(copy.deepcopy(clean), _mrfi_config(rate, selector))
        with fi_model.golden_run():
            golden = _forward(fi_model, inputs)
        if quantized_golden is None:
            quantized_golden = golden
            golden_accuracy = _accuracy(golden, labels)
            if log is not None and 0.0 not in config.fi_word_event_rates:
                log({
                    "fault/configured_word_event_rate": 0.0,
                    "fault/curve/accuracy_pct": 100.0 * golden_accuracy,
                    "fault/curve/accuracy_drop_pct_points": 0.0,
                    "fault/curve/prediction_change_rate": 0.0,
                })
        elif not torch.equal(golden, quantized_golden):
            raise RuntimeError("MRFI quantized golden changed between fault rates")

        accuracies: list[float] = []
        changes: list[float] = []
        matches: list[float] = []
        golden_predictions = golden.argmax(1)
        interval = max(1, config.fi_num_campaigns // 10)
        for campaign in range(config.fi_num_campaigns):
            _seed_fault_rng(_campaign_seed(config.fi_seed, rate, campaign))
            faulty = _forward(fi_model, inputs)
            predictions = faulty.argmax(1)
            accuracies.append(float(predictions.eq(labels).float().mean().item()))
            changes.append(float(predictions.ne(golden_predictions).float().mean().item()))
            matches.append(float(faulty.eq(golden).all(dim=1).float().mean().item()))
            if (campaign + 1) % interval == 0 or campaign + 1 == config.fi_num_campaigns:
                progress.update(
                    rate_index * config.fi_num_campaigns + campaign + 1,
                    f"r={rate:g}, campaign {campaign + 1}/{config.fi_num_campaigns}",
                )
        accuracy = _summary(accuracies)
        prediction_changes = _summary(changes)
        drop = 100.0 * (golden_accuracy - accuracy["mean"])
        rates[str(float(rate))] = {
            "configured_word_event_rate": float(rate),
            "nominal_bit_error_rate": float(rate) / 8,
            "accuracy": accuracy,
            "accuracy_drop_pct_points": drop,
            "prediction_change_rate": prediction_changes,
            "exact_logit_match_rate": _summary(matches),
        }
        if log is not None:
            log({
                "fault/configured_word_event_rate": float(rate),
                "fault/curve/accuracy_pct": 100.0 * accuracy["mean"],
                "fault/curve/accuracy_drop_pct_points": drop,
                "fault/curve/prediction_change_rate": prediction_changes["mean"],
            })
    return {
        "backend": "mrfi_int8",
        "fp32_accuracy": _accuracy(fp32_logits, labels),
        "quantized_golden_accuracy": golden_accuracy,
        "samples": int(labels.numel()),
        "campaigns_per_rate": config.fi_num_campaigns,
        "campaign_seed_scheme": "base + stable_hash(float(rate).hex()) + campaign",
        "rates": rates,
    }


def run_fault_injection(
    model: nn.Module,
    test_loader: Iterable[Sequence[Any]],
    device: torch.device | str,
    config: ExperimentConfig,
    *,
    log: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    config.validate()
    require_split(test_loader, "test", "fault injection")
    device = torch.device(device)
    selector = "RandomPositionByRate"
    if device.type == "cpu" and torch.cuda.is_available():
        selector = "samp_cpu_positions_by_rate"
        add_function(selector, _cpu_positions)
    device_context = torch.cuda.device(device) if device.type == "cuda" else nullcontext()
    with _preserve_rng_state(), device_context:
        batch = next(iter(test_loader), None)
        if batch is None:
            raise ValueError("Fault evaluation needs a nonempty test batch")
        inputs, labels = batch[:2]
        if len(labels) != config.fi_batch_size:
            raise ValueError(f"Fault evaluation needs one batch of {config.fi_batch_size} test images")
        return _evaluate_campaigns(
            model, inputs.to(device), labels.to(device), config, selector, log
        )
