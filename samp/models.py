"""ResNet-18 and ResNet-20 definitions for 32x32 images.
"""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .config import num_classes


def _initialize_weight(module: nn.Module) -> None:
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.kaiming_normal_(module.weight)


class ResNet20Block(nn.Module):
    expansion = 1

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, 3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, 3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu2 = nn.ReLU()

        if stride == 1 and in_channels == out_channels:
            self.shortcut: nn.Module = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                )
            )

    @torch.no_grad()
    def initialize_projection_as_option_a(self) -> None:
        if not isinstance(self.shortcut, nn.Sequential) or not self.shortcut:
            return
        projection = self.shortcut[0]
        if not isinstance(projection, nn.Conv2d):
            return
        if projection.out_channels != 2 * projection.in_channels:
            raise ValueError("Option-A projection expects twice as many output channels")
        projection.weight.zero_()
        offset = (projection.out_channels - projection.in_channels) // 2
        indices = torch.arange(projection.in_channels)
        projection.weight[offset + indices, indices, 0, 0] = 1.0

    def forward(self, inputs: Tensor) -> Tensor:
        outputs = self.relu1(self.bn1(self.conv1(inputs)))
        outputs = self.bn2(self.conv2(outputs))
        return self.relu2(outputs + self.shortcut(inputs))


class ResNet20(nn.Module):
    def __init__(self, classes: int) -> None:
        super().__init__()
        self.in_channels = 16
        self.conv1 = nn.Conv2d(3, 16, 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.layer1 = self._make_layer(16, blocks=3, stride=1)
        self.layer2 = self._make_layer(32, blocks=3, stride=2)
        self.layer3 = self._make_layer(64, blocks=3, stride=2)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.linear = nn.Linear(64, classes)
        self.apply(_initialize_weight)
        for module in self.modules():
            if isinstance(module, ResNet20Block):
                module.initialize_projection_as_option_a()

    def _make_layer(self, channels: int, blocks: int, stride: int) -> nn.Sequential:
        result: list[nn.Module] = []
        for block_stride in [stride] + [1] * (blocks - 1):
            result.append(ResNet20Block(self.in_channels, channels, block_stride))
            self.in_channels = channels
        return nn.Sequential(*result)

    def forward(self, inputs: Tensor) -> Tensor:
        outputs = F.relu(self.bn1(self.conv1(inputs)))
        outputs = self.layer1(outputs)
        outputs = self.layer2(outputs)
        outputs = self.layer3(outputs)
        outputs = self.avg_pool(outputs)
        return self.linear(torch.flatten(outputs, 1))


class ResNet18Block(nn.Module):
    expansion = 1

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.residual_function = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        )
        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Sequential()

    def forward(self, inputs: Tensor) -> Tensor:
        return F.relu(self.residual_function(inputs) + self.shortcut(inputs))


class ResNet18(nn.Module):

    def __init__(self, classes: int) -> None:
        super().__init__()
        self.in_channels = 64
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.conv2_x = self._make_layer(64, blocks=2, stride=1)
        self.conv3_x = self._make_layer(128, blocks=2, stride=2)
        self.conv4_x = self._make_layer(256, blocks=2, stride=2)
        self.conv5_x = self._make_layer(512, blocks=2, stride=2)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, classes)

    def _make_layer(self, channels: int, blocks: int, stride: int) -> nn.Sequential:
        result: list[nn.Module] = []
        for block_stride in [stride] + [1] * (blocks - 1):
            result.append(ResNet18Block(self.in_channels, channels, block_stride))
            self.in_channels = channels
        return nn.Sequential(*result)

    def forward(self, inputs: Tensor) -> Tensor:
        outputs = self.conv1(inputs)
        outputs = self.conv2_x(outputs)
        outputs = self.conv3_x(outputs)
        outputs = self.conv4_x(outputs)
        outputs = self.conv5_x(outputs)
        outputs = self.avg_pool(outputs)
        return self.fc(torch.flatten(outputs, 1))


def build_model(dataset: str, model_name: str) -> nn.Module:
    classes = num_classes(dataset)
    name = model_name.lower()
    if name == "resnet18":
        return ResNet18(classes)
    if name == "resnet20":
        return ResNet20(classes)
    raise ValueError(f"Unsupported model: {model_name}")


_RESNET20_PROJECTION_KEYS = {
    "layer2.0.shortcut.0.weight",
    "layer3.0.shortcut.0.weight",
}


def _state_dict_from_payload(payload: Any) -> Mapping[str, Tensor]:
    if isinstance(payload, Mapping) and "state_dict" in payload:
        payload = payload["state_dict"]
    if not isinstance(payload, Mapping) or not all(
        isinstance(key, str) and isinstance(value, Tensor)
        for key, value in payload.items()
    ):
        raise TypeError("Checkpoint must be a state_dict or contain a state_dict")
    if payload and all(key.startswith("module.") for key in payload):
        return {key.removeprefix("module."): value for key, value in payload.items()}
    return payload  # type: ignore[return-value]


def load_pretrained_checkpoint(
    model: nn.Module,
    checkpoint: str | Path,
    *,
    model_name: str,
) -> dict[str, Any]:
    """Load a tensor checkpoint, adapting the two legacy Option-A shortcuts."""

    path = Path(checkpoint)
    if not path.is_file():
        raise FileNotFoundError(
            f"Pretrained checkpoint not found: {path}. "
            "Use the bundled checkpoint or pass a compatible state dict with --checkpoint."
        )
    with path.open("rb") as handle:
        sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
        handle.seek(0)
        payload = torch.load(handle, map_location="cpu", weights_only=True)
    state_dict = _state_dict_from_payload(payload)
    incompatible = model.load_state_dict(state_dict, strict=False)
    missing = set(incompatible.missing_keys)
    unexpected = set(incompatible.unexpected_keys)
    allowed_missing = _RESNET20_PROJECTION_KEYS if model_name.lower() == "resnet20" else set()
    if unexpected or missing not in (set(), allowed_missing):
        raise RuntimeError(
            "Checkpoint/model mismatch. "
            f"missing={sorted(missing)}, allowed_missing={sorted(allowed_missing)}, "
            f"unexpected={sorted(unexpected)}"
        )
    return {
        "path": str(path.resolve()),
        "sha256": sha256,
        "missing_keys": sorted(missing),
        "topology_adapted": bool(missing),
    }


def parameter_count(model: nn.Module) -> int:
    return int(sum(parameter.numel() for parameter in model.parameters()))


def faultable_weight_count(model: nn.Module) -> int:
    return int(
        sum(
            module.weight.numel()
            for module in model.modules()
            if isinstance(module, (nn.Conv2d, nn.Linear)) and module.weight is not None
        )
    )


__all__ = [
    "ResNet18",
    "ResNet20",
    "build_model",
    "faultable_weight_count",
    "load_pretrained_checkpoint",
    "parameter_count",
]
