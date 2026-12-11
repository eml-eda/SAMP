"""helpers for SAMP experiments"""

from __future__ import annotations

import json
import os
from pathlib import Path
import random
import time
from typing import Any, Mapping

import numpy as np
import torch


def set_seed(seed: int, *, allow_tf32: bool, deterministic: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.allow_tf32 = allow_tf32
    torch.set_float32_matmul_precision("high" if allow_tf32 else "highest")


def format_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {seconds:02d}s"
    return f"{seconds}s"


class PhaseProgress:
    """one progress line per epoch or periodic campaign checkpoint"""

    def __init__(self, phase: str, total: int, unit: str) -> None:
        self.phase = phase
        self.total = total
        self.unit = unit
        self.started = time.perf_counter()

    def start(self, detail: str = "") -> None:
        suffix = f" | {detail}" if detail else ""
        print(f"[{self.phase}] starting: {self.total} {self.unit}{suffix}", flush=True)

    def update(self, completed: int, detail: str = "") -> None:
        elapsed = time.perf_counter() - self.started
        eta = elapsed * (self.total - completed) / completed if completed else float("nan")
        suffix = f" | {detail}" if detail else ""
        print(
            f"[{self.phase}] {completed}/{self.total} {self.unit} "
            f"({100.0 * completed / self.total:.1f}%) | "
            f"elapsed {format_duration(elapsed)} | ETA {format_duration(eta)}{suffix}",
            flush=True,
        )


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "numel") and value.numel() == 1:
        return value.item()
    return value


def write_json(path: str | Path, payload: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(_jsonable(payload), handle, indent=2, sort_keys=True, allow_nan=False)
    temporary.replace(path)


__all__ = ["PhaseProgress", "format_duration", "set_seed", "write_json"]
