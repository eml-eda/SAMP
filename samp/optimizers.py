"""standard SAM and ASAM optimizer wrapper."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Type

import torch
from torch import Tensor, nn
from torch.optim import Optimizer


class SharpnessAwareOptimizer(Optimizer):
    """two-step SAM/ASAM.

    ``mode='standard'`` implements SAM.  
    ``mode='adaptive'`` uses the ASAM geometry (``|w|`` in the gradient norm and ``w^2`` in the perturbation).
    """

    def __init__(
        self,
        parameters: Iterable[nn.Parameter],
        base_optimizer: Type[Optimizer],
        *,
        rho: float,
        mode: str,
        **kwargs: Any,
    ) -> None:
        if rho < 0.0:
            raise ValueError("rho cannot be negative")
        if mode not in {"standard", "adaptive"}:
            raise ValueError("mode must be standard or adaptive")
        defaults = {"rho": float(rho), "mode": mode, **kwargs}
        super().__init__(parameters, defaults)
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        for group in self.param_groups:
            group["rho"] = float(rho)
            group["mode"] = mode
        self.defaults.update(self.base_optimizer.defaults)
        self.mode = mode
        self._saved: list[nn.Parameter] = []

    @property
    def is_perturbed(self) -> bool:
        return bool(self._saved)

    def _gradient_norm(self) -> Tensor:
        terms: list[Tensor] = []
        device = self.param_groups[0]["params"][0].device
        for group in self.param_groups:
            adaptive = group["mode"] == "adaptive"
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                gradient = parameter.grad
                if adaptive:
                    gradient = parameter.detach().abs() * gradient
                terms.append(gradient.norm(p=2).to(device))
        if not terms:
            return torch.zeros((), device=device)
        return torch.stack(terms).norm(p=2)

    @torch.no_grad()
    def first_step(self, *, zero_grad: bool = False) -> None:
        if self.is_perturbed:
            raise RuntimeError("SAM first_step called twice without restoration")
        norm = self._gradient_norm()
        for group in self.param_groups:
            scale = group["rho"] / (norm + 1.0e-12)
            adaptive = group["mode"] == "adaptive"
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                self.state[parameter]["sam_old_parameter"] = parameter.detach().clone()
                perturbation = parameter.grad * scale.to(parameter)
                if adaptive:
                    perturbation = parameter.detach().pow(2) * perturbation
                parameter.add_(perturbation)
                self._saved.append(parameter)
        if zero_grad:
            self.zero_grad(set_to_none=True)

    @torch.no_grad()
    def _restore(self) -> None:
        # restore saved weights even when the second pass has no gradient for them
        for parameter in self._saved:
            old = self.state[parameter].pop("sam_old_parameter", None)
            if old is None:
                raise RuntimeError("SAM restoration state is missing")
            parameter.copy_(old)
        self._saved.clear()

    @torch.no_grad()
    def second_step(self, *, zero_grad: bool = False) -> None:
        if not self.is_perturbed:
            raise RuntimeError("SAM second_step called without first_step")
        self._restore()
        self.base_optimizer.step()
        if zero_grad:
            self.zero_grad(set_to_none=True)

    @torch.no_grad()
    def abort_step(self, *, zero_grad: bool = False) -> None:
        if self.is_perturbed:
            self._restore()
        if zero_grad:
            self.zero_grad(set_to_none=True)

    def step(self, closure=None):
        if closure is None:
            raise RuntimeError("SAM requires a closure when step() is used")
        closure = torch.enable_grad()(closure)
        self.first_step(zero_grad=True)
        try:
            loss = closure()
            self.second_step(zero_grad=True)
            return loss
        except Exception:
            self.abort_step(zero_grad=True)
            raise

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self.base_optimizer.param_groups = self.param_groups


def build_weight_optimizer(
    parameters: Iterable[nn.Parameter],
    *,
    method: str,
    learning_rate: float,
    rho: float,
    momentum: float,
    weight_decay: float,
) -> Optimizer:
    common = {
        "lr": learning_rate,
        "momentum": momentum,
        "weight_decay": weight_decay,
    }
    if method == "sgd":
        return torch.optim.SGD(parameters, **common)
    if method == "sam":
        return SharpnessAwareOptimizer(
            parameters, torch.optim.SGD, rho=rho, mode="standard", **common
        )
    if method == "asam":
        return SharpnessAwareOptimizer(
            parameters, torch.optim.SGD, rho=rho, mode="adaptive", **common
        )
    raise ValueError(f"Unsupported optimizer method: {method}")


__all__ = ["SharpnessAwareOptimizer", "build_weight_optimizer"]
