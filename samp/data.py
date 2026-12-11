"""Disjoint train, mask-validation, fine-tuning-validation, and test loaders."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms


@dataclass(frozen=True)
class SplitIndices:
    train: tuple[int, ...]
    mask_validation: tuple[int, ...]
    finetune_validation: tuple[int, ...]


@dataclass(frozen=True)
class LoaderBundle:
    train: DataLoader
    mask_validation: DataLoader
    finetune_validation: DataLoader
    test: DataLoader
    indices: SplitIndices


class IndexedDataset(Dataset):
    def __init__(self, dataset: Dataset) -> None:
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int):
        inputs, target = self.dataset[index]
        return inputs, target, int(index)


def require_split(loader: object, expected: str | tuple[str, ...], role: str) -> None:
    actual = getattr(loader, "split_name", None)
    allowed = (expected,) if isinstance(expected, str) else expected
    if actual not in allowed:
        raise ValueError(f"{role} requires split {allowed}, received {actual!r}")


def shutdown_dataloaders(bundle: LoaderBundle) -> None:
    """Stop persistent workers as soon as a phase has finished.

    PyTorch otherwise keeps every iterated persistent loader alive while its
    bundle remains referenced.  The pipeline builds phase-specific bundles
    because their batch sizes differ, so retaining old workers would waste CPU
    memory, pinned buffers, and Windows page-file capacity.
    """

    for loader in (
        bundle.train,
        bundle.mask_validation,
        bundle.finetune_validation,
        bundle.test,
    ):
        iterator = getattr(loader, "_iterator", None)
        shutdown = getattr(iterator, "_shutdown_workers", None)
        if callable(shutdown):
            shutdown()
        # clear the prefetch queue and let the next pass start fresh
        if iterator is not None:
            loader._iterator = None  # type: ignore[attr-defined]


def _seed_worker(_: int) -> None:
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)


def _transforms(dataset: str) -> tuple[transforms.Compose, transforms.Compose]:
    if dataset == "cifar10":
        mean, std = (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
        train_prefix = [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()]
        eval_prefix: list[object] = []
    elif dataset == "cifar100":
        mean, std = (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)
        train_prefix = [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()]
        eval_prefix = []
    elif dataset == "gtsrb":
        mean, std = (0.3337, 0.3064, 0.3171), (0.2672, 0.2564, 0.2629)
        # flipping some traffic signs changes their meaning
        train_prefix = [transforms.Resize((32, 32)), transforms.RandomCrop(32, padding=4)]
        eval_prefix = [transforms.Resize((32, 32))]
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")
    train = transforms.Compose(
        [*train_prefix, transforms.ToTensor(), transforms.Normalize(mean, std)]
    )
    evaluation = transforms.Compose(
        [*eval_prefix, transforms.ToTensor(), transforms.Normalize(mean, std)]
    )
    return train, evaluation


def _datasets(dataset: str, root: Path, download: bool) -> tuple[Dataset, Dataset, Dataset]:
    train_transform, eval_transform = _transforms(dataset)
    if dataset == "cifar10":
        augmented = datasets.CIFAR10(root=root, train=True, download=download, transform=train_transform)
        clean = datasets.CIFAR10(root=root, train=True, download=download, transform=eval_transform)
        test = datasets.CIFAR10(root=root, train=False, download=download, transform=eval_transform)
    elif dataset == "cifar100":
        augmented = datasets.CIFAR100(root=root, train=True, download=download, transform=train_transform)
        clean = datasets.CIFAR100(root=root, train=True, download=download, transform=eval_transform)
        test = datasets.CIFAR100(root=root, train=False, download=download, transform=eval_transform)
    elif dataset == "gtsrb":
        augmented = datasets.GTSRB(root=root, split="train", download=download, transform=train_transform)
        clean = datasets.GTSRB(root=root, split="train", download=download, transform=eval_transform)
        test = datasets.GTSRB(root=root, split="test", download=download, transform=eval_transform)
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")
    return augmented, clean, test


def _split_indices(size: int, fraction: float, seed: int) -> SplitIndices:
    validation_size = int(np.floor(fraction * size))
    if validation_size < 1 or size - 2 * validation_size < 1:
        raise ValueError("Dataset is too small for the requested split")
    permutation = torch.randperm(size, generator=torch.Generator().manual_seed(seed)).tolist()
    train_end = size - 2 * validation_size
    mask_end = size - validation_size
    return SplitIndices(
        train=tuple(permutation[:train_end]),
        mask_validation=tuple(permutation[train_end:mask_end]),
        finetune_validation=tuple(permutation[mask_end:]),
    )


def build_dataloaders(
    dataset: str,
    *,
    batch_size: int,
    validation_fraction: float,
    data_root: str | Path,
    split_seed: int,
    loader_seed: int,
    num_workers: int,
    pin_memory: bool,
    download: bool = True,
) -> LoaderBundle:
    dataset = dataset.lower()
    augmented, clean, test = _datasets(dataset, Path(data_root), download)
    indices = _split_indices(len(augmented), validation_fraction, split_seed)
    if len(augmented) != len(clean):
        raise RuntimeError("Augmented and deterministic dataset views differ in size")

    persistent = num_workers > 0

    def make_loader(view: Dataset, *, shuffle: bool, split: str, offset: int) -> DataLoader:
        kwargs = dict(
            dataset=view,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent,
            worker_init_fn=_seed_worker if num_workers else None,
            generator=torch.Generator().manual_seed(loader_seed + offset),
        )
        if num_workers:
            kwargs["prefetch_factor"] = 2
        loader = DataLoader(**kwargs)
        loader.split_name = split  # type: ignore[attr-defined]
        return loader

    return LoaderBundle(
        train=make_loader(Subset(augmented, indices.train), shuffle=True, split="train", offset=1),
        mask_validation=make_loader(
            Subset(clean, indices.mask_validation), shuffle=False, split="mask_validation", offset=2
        ),
        finetune_validation=make_loader(
            Subset(clean, indices.finetune_validation), shuffle=False, split="finetune_validation", offset=3
        ),
        test=make_loader(IndexedDataset(test), shuffle=False, split="test", offset=4),
        indices=indices,
    )


__all__ = [
    "LoaderBundle",
    "SplitIndices",
    "build_dataloaders",
    "require_split",
    "shutdown_dataloaders",
]
