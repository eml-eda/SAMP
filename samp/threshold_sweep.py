"""Post-search calibration of PLiNIO PIT's hard channel threshold.

PIT learns continuous ``alpha`` mask parameters but exports the architecture
obtained after hard thresholding them.  A fixed threshold (normally 0.5) can
therefore miss the requested parameter budget even when the learned ranking of
channels is useful.  This module enumerates every distinct hard architecture
reachable by one *global* feature-mask threshold and selects the one whose PIT
parameter cost is closest to the requested target.

The selected threshold is intentionally left installed on all PIT
layers so that a subsequent ``pit_model.export()`` uses exactly that mask.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, Optional, Sequence, Tuple

import torch
from torch import nn

from plinio.methods.pit.nn import PITModule


# The predecessor of 1.0 in float32.  PIT's keep-alive and frozen output masks
# use the value 1.0 and its binarizer uses ``theta > threshold``.  A threshold
# of 1.0 would therefore remove even channels that PIT promises to keep alive.
DEFAULT_MAX_THRESHOLD = 0.9999999403953552
DEFAULT_MIN_THRESHOLD = -1.0e-6


@torch.no_grad()
def normalize_trainable_feature_mask_scale(
    pit_model: nn.Module,
    *,
    maximum_value: float = DEFAULT_MAX_THRESHOLD,
) -> float:
    """Uniformly rescale trainable feature-mask alphas below the keep-alive value.

    PLiNIO represents channels that must survive with an effective theta of exactly 1.0.
    A global threshold therefore must stay below 1.0.
    Search alphas are unconstrained, however, and Adam can move them above 1.0.
    This post-search rescaling multiplies every *trainable* feature alpha by one common positive factor,
    preserving their complete global ranking while making every ranked architecture reachable below the reserved keep-alive endpoint.
    It is intended only immediately before the threshold sweep.
    """

    if not math.isfinite(maximum_value) or not 0.0 < maximum_value < 1.0:
        raise ValueError("maximum_value must be finite and lie in (0, 1)")
    parameters: list[torch.Tensor] = []
    seen: set[int] = set()
    for module in _thresholded_pit_modules(pit_model):
        masker = getattr(module, "out_features_masker", None)
        alpha = getattr(masker, "alpha", None)
        if (
            isinstance(alpha, torch.Tensor)
            and alpha.requires_grad
            and id(alpha) not in seen
        ):
            seen.add(id(alpha))
            parameters.append(alpha)
    if not parameters:
        raise ValueError("the PIT model has no trainable feature-mask alphas")
    maximum = max(float(parameter.detach().abs().max().item()) for parameter in parameters)
    if not math.isfinite(maximum):
        raise ValueError("PIT feature-mask alphas contain NaN or infinity")
    if maximum <= maximum_value:
        return 1.0
    # leave headroom for float32 rounding below the keep-alive value
    safe_maximum = min(
        maximum_value,
        1.0 - 4.0 * torch.finfo(torch.float32).eps,
    )
    factor = safe_maximum / maximum
    for parameter in parameters:
        parameter.mul_(factor)
    return float(factor)


@dataclass(frozen=True)
class ThresholdCandidate:
    """One hard architecture visited by the threshold sweep."""

    threshold: float
    cost: float


@dataclass(frozen=True)
class ThresholdSweepResult:
    """Summary of the selected hard threshold and achieved parameter budget."""

    threshold: float
    initial_cost: float
    target_sparsity: float
    target_cost: float
    achieved_cost: float
    achieved_sparsity: float
    absolute_cost_gap: float
    relative_cost_gap: float
    candidate_count: int
    thresholded_module_count: int
    monotonic_nonincreasing: bool
    candidates: Tuple[ThresholdCandidate, ...] = field(repr=False)

    def to_metrics(self) -> Dict[str, float]:
        """Return the compact scalar set intended for console/W&B reporting."""

        return {
            "threshold": self.threshold,
            "target_sparsity": self.target_sparsity,
            "target_cost": self.target_cost,
            "achieved_cost": self.achieved_cost,
            "achieved_sparsity": self.achieved_sparsity,
            "absolute_cost_gap": self.absolute_cost_gap,
        }


def _thresholded_pit_modules(model: nn.Module) -> Tuple[nn.Module, ...]:
    modules = tuple(
        module
        for module in model.modules()
        if isinstance(module, PITModule)
        and hasattr(module, "binarization_threshold")
    )
    if not modules:
        raise ValueError("the model contains no thresholded PIT layers")
    return modules


def _feature_mask_breakpoints(modules: Sequence[nn.Module]) -> Tuple[float, ...]:
    """collect distinct values at which a PIT output-feature mask changes.

    Values are read from each masker's public ``theta`` property rather than from raw parameters.
    This respects PIT's absolute-value transform, keep-alive channels, frozen output masks, concatenated masks, and shared maskers.
    Duplicates caused by shared masks are removed.
    """

    tensors = []
    for module in modules:
        masker = getattr(module, "out_features_masker", None)
        theta = getattr(masker, "theta", None)
        if isinstance(theta, torch.Tensor):
            tensors.append(theta.detach().reshape(-1).cpu())

    if not tensors:
        raise ValueError("the PIT layers expose no output-feature mask values")

    values = torch.cat(tensors)
    if not bool(torch.isfinite(values).all()):
        raise ValueError("PIT feature masks contain NaN or infinite values")

    unique = torch.unique(values.to(dtype=torch.float64), sorted=True)
    return tuple(float(value.item()) for value in unique)


def _set_threshold(modules: Sequence[nn.Module], threshold: float) -> None:
    for module in modules:
        module.binarization_threshold = float(threshold)  # type: ignore[attr-defined]


def _read_hard_cost(model: nn.Module, cost_name: Optional[str]) -> float:
    get_cost = getattr(model, "get_cost", None)
    if not callable(get_cost):
        raise TypeError("the supplied model does not provide PIT get_cost()")
    with torch.no_grad():
        value = get_cost() if cost_name is None else get_cost(cost_name)
    if not isinstance(value, torch.Tensor) or value.numel() != 1:
        raise TypeError("PIT get_cost() must return a scalar tensor")
    result = float(value.detach().item())
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"invalid PIT cost returned during threshold sweep: {result}")
    return result


def _candidate_thresholds(
    breakpoints: Sequence[float],
    minimum_threshold: float,
    maximum_threshold: float,
) -> Tuple[float, ...]:
    candidates = {float(minimum_threshold), float(maximum_threshold)}
    # each mask value is a breakpoint because PIT keeps only values above the threshold
    candidates.update(
        value
        for value in breakpoints
        if minimum_threshold < value <= maximum_threshold
    )
    return tuple(sorted(candidates))


def sweep_pit_threshold(
    pit_model: nn.Module,
    *,
    target_sparsity: float,
    initial_cost: Optional[float] = None,
    cost_name: Optional[str] = "params",
    minimum_threshold: float = DEFAULT_MIN_THRESHOLD,
    maximum_threshold: float = DEFAULT_MAX_THRESHOLD,
) -> ThresholdSweepResult:
    """Select the global PIT threshold closest to a requested parameter budget.

    Args:
        pit_model: A PLiNIO :class:`PIT` model after architecture search.
        target_sparsity: Fraction of the original PIT parameter cost to remove.
            For example, ``0.2`` requests a cost equal to ``0.8 * initial_cost``.
        initial_cost: Original unpruned PIT cost.  Supplying the value recorded
            before pruning is recommended.  If omitted, the all-active cost at
            ``minimum_threshold`` is used.
        cost_name: Name passed to ``PIT.get_cost``.  Use ``None`` when PIT was
            constructed with a single unnamed cost specification.
        minimum_threshold: Negative threshold used to represent the all-active
            endpoint, including learned mask values that are exactly zero.
        maximum_threshold: Must remain below 1.0 so PIT keep-alive and frozen
            output channels cannot be accidentally removed.

    Returns:
        A result containing the complete cost curve.  The model is left at the
        selected threshold and its previous discrete/continuous-cost setting is
        restored.

    Tie-breaking never changes the primary criterion (absolute cost distance).
    If two architectures are equally close, the one at or below the budget is
    preferred, then the threshold closest to the pre-sweep threshold.
    """

    if not math.isfinite(target_sparsity) or not 0.0 <= target_sparsity <= 1.0:
        raise ValueError("target_sparsity must be finite and lie in [0, 1]")
    if not math.isfinite(minimum_threshold) or minimum_threshold >= 0.0:
        raise ValueError("minimum_threshold must be a finite negative value")
    if (
        not math.isfinite(maximum_threshold)
        or maximum_threshold <= minimum_threshold
        or maximum_threshold >= 1.0
    ):
        raise ValueError("maximum_threshold must be finite, above the minimum, and below 1")

    modules = _thresholded_pit_modules(pit_model)
    original_thresholds = tuple(
        float(module.binarization_threshold)  # type: ignore[attr-defined]
        for module in modules
    )
    reference_threshold = (
        original_thresholds[0]
        if all(value == original_thresholds[0] for value in original_thresholds)
        else 0.5
    )
    breakpoints = _feature_mask_breakpoints(modules)
    thresholds = _candidate_thresholds(
        breakpoints,
        minimum_threshold,
        maximum_threshold,
    )

    had_discrete_cost = hasattr(pit_model, "discrete_cost")
    original_discrete_cost = getattr(pit_model, "discrete_cost", None)
    candidate_records = []

    try:
        if had_discrete_cost:
            pit_model.discrete_cost = True  # type: ignore[attr-defined]

        if initial_cost is None:
            _set_threshold(modules, minimum_threshold)
            resolved_initial_cost = _read_hard_cost(pit_model, cost_name)
        else:
            resolved_initial_cost = float(initial_cost)
        if not math.isfinite(resolved_initial_cost) or resolved_initial_cost <= 0.0:
            raise ValueError("initial_cost must be finite and strictly positive")

        target_cost = resolved_initial_cost * (1.0 - target_sparsity)
        for threshold in thresholds:
            _set_threshold(modules, threshold)
            candidate_records.append(
                ThresholdCandidate(
                    threshold=threshold,
                    cost=_read_hard_cost(pit_model, cost_name),
                )
            )

        comparison_tolerance = 1.0e-12 * max(1.0, resolved_initial_cost)

        def selection_key(candidate: ThresholdCandidate):
            gap = abs(candidate.cost - target_cost)
            over_budget = candidate.cost > target_cost + comparison_tolerance
            return (
                gap,
                int(over_budget),
                abs(candidate.threshold - reference_threshold),
                candidate.threshold,
            )

        selected = min(candidate_records, key=selection_key)
        _set_threshold(modules, selected.threshold)
    except Exception:
        for module, threshold in zip(modules, original_thresholds):
            module.binarization_threshold = threshold  # type: ignore[attr-defined]
        raise
    finally:
        if had_discrete_cost:
            pit_model.discrete_cost = original_discrete_cost  # type: ignore[attr-defined]

    achieved_sparsity = 1.0 - selected.cost / resolved_initial_cost
    absolute_gap = abs(selected.cost - target_cost)
    relative_denominator = target_cost if target_cost > 0.0 else resolved_initial_cost
    monotonic_tolerance = 1.0e-9 * max(1.0, resolved_initial_cost)
    monotonic = all(
        later.cost <= earlier.cost + monotonic_tolerance
        for earlier, later in zip(candidate_records, candidate_records[1:])
    )

    return ThresholdSweepResult(
        threshold=selected.threshold,
        initial_cost=resolved_initial_cost,
        target_sparsity=target_sparsity,
        target_cost=target_cost,
        achieved_cost=selected.cost,
        achieved_sparsity=achieved_sparsity,
        absolute_cost_gap=absolute_gap,
        relative_cost_gap=absolute_gap / relative_denominator,
        candidate_count=len(candidate_records),
        thresholded_module_count=len(modules),
        monotonic_nonincreasing=monotonic,
        candidates=tuple(candidate_records),
    )
