"""matrix-free curvature diagnostics for the final FP32 model."""

from __future__ import annotations

import copy
import math
from typing import Iterable, Sequence

import torch
from torch import Tensor, nn
from torch.nn.functional import cross_entropy

from .data import require_split


def _hessian_product(
    model: nn.Module,
    batches: Sequence[tuple[Tensor, Tensor]],
    parameters: tuple[nn.Parameter, ...],
    vector: Tensor,
    samples: int,
) -> Tensor:
    directions = vector.split([parameter.numel() for parameter in parameters])
    product = torch.zeros_like(vector)
    for inputs, targets in batches:
        loss = cross_entropy(model(inputs), targets, reduction="sum")
        gradients = torch.autograd.grad(loss, parameters, create_graph=True)
        directional_gradient = sum(
            torch.dot(gradient.reshape(-1), direction)
            for gradient, direction in zip(gradients, directions)
        )
        hessian_vectors = torch.autograd.grad(directional_gradient, parameters)
        product.add_(torch.cat([part.reshape(-1) for part in hessian_vectors]))
    return product / samples


@torch.enable_grad()
def compute_hessian(
    model: nn.Module,
    validation_loader: Iterable[Sequence[Tensor]],
    device: torch.device | str,
    *,
    seed: int,
    samples: int = 1000,
    batch_size: int = 128,
    max_iterations: int = 20,
    relative_tolerance: float = 1e-3,
    probes: int = 20,
) -> dict[str, int | float | str]:
    """Estimate the dominant eigenvalue and trace on fixed validation images."""

    require_split(validation_loader, "finetune_validation", "Hessian estimation")
    if min(samples, batch_size, max_iterations, probes) < 1:
        raise ValueError("Hessian sample, batch, iteration, and probe counts must be positive")
    if not math.isfinite(relative_tolerance) or relative_tolerance < 0:
        raise ValueError("Hessian relative tolerance must be finite and non-negative")

    inputs, labels = [], []
    remaining = samples
    for batch in validation_loader:
        inputs.append(batch[0][:remaining])
        labels.append(batch[1][:remaining])
        remaining -= len(labels[-1])
        if remaining == 0:
            break
    if remaining:
        raise ValueError(f"Hessian estimation needs {samples} validation images")
    inputs_by_batch = torch.cat(inputs).to(device).split(batch_size)
    labels_by_batch = torch.cat(labels).to(device).split(batch_size)
    batches = list(zip(inputs_by_batch, labels_by_batch))

    working = copy.deepcopy(model).to(device).float().eval()
    parameters = tuple(parameter for parameter in working.parameters() if parameter.requires_grad)
    if not parameters:
        raise ValueError("Hessian estimation needs trainable parameters")
    size = sum(parameter.numel() for parameter in parameters)
    generator = torch.Generator(device=device).manual_seed(seed)
    vector = torch.randn(size, generator=generator, device=device, dtype=torch.float32)
    vector /= vector.norm()
    previous = None
    for iteration in range(1, max_iterations + 1):
        hessian_vector = _hessian_product(working, batches, parameters, vector, samples)
        eigenvalue = float(vector.dot(hessian_vector))
        norm = float(hessian_vector.norm())
        if not math.isfinite(norm):
            raise FloatingPointError("Hessian-vector product is non-finite")
        if norm == 0.0 or (
            previous is not None
            and abs(eigenvalue - previous) <= relative_tolerance * max(abs(previous), 1e-12)
        ):
            break
        vector = hessian_vector / norm
        previous = eigenvalue

    estimates = []
    for _ in range(probes):
        signs = torch.randint(0, 2, (size,), generator=generator, device=device)
        probe = signs.float().mul_(2).sub_(1)
        hessian_vector = _hessian_product(working, batches, parameters, probe, samples)
        estimates.append(float(probe.dot(hessian_vector)))

    return {
        "dominant_eigenvalue": eigenvalue,
        "trace": math.fsum(estimates) / probes,
        "examples": samples,
        "batch_size": batch_size,
        "data_split": "finetune_validation",
        "parameter_count": size,
        "power_iterations": iteration,
        "power_iterations_max": max_iterations,
        "power_relative_tolerance": relative_tolerance,
        "hutchinson_probes": probes,
        "seed": seed,
    }
