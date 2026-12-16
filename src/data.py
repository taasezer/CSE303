"""CIFAR-10 dataset loading and deterministic stratified subset splitting."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from src.config import (
    BATCH_SIZE,
    CIFAR10_MEAN,
    CIFAR10_STD,
    DATA_DIR,
    DEFAULT_NUM_WORKERS,
    SEEDS,
    SPLITS_PATH,
    SUBSET_SIZES,
)


def get_cifar10_transform() -> transforms.Compose:
    """Return the canonical deterministic preprocessing transform for CIFAR-10.

    Applied identically to both training and test sets to ensure a fair
    comparison across MLP and CNN architectures.
    """
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )


def load_cifar10_datasets(
    data_dir: Path | str = DATA_DIR,
    download: bool = True,
) -> tuple[datasets.CIFAR10, datasets.CIFAR10]:
    """Download (if needed) and return normalized CIFAR-10 train and test datasets."""
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)
    transform = get_cifar10_transform()
    train_dataset = datasets.CIFAR10(
        root=str(data_path),
        train=True,
        download=download,
        transform=transform,
    )
    test_dataset = datasets.CIFAR10(
        root=str(data_path),
        train=False,
        download=download,
        transform=transform,
    )
    return train_dataset, test_dataset


def _compute_stratified_indices(
    targets: Sequence[int],
    subset_size: int,
    seed: int,
) -> list[int]:
    """Compute deterministic stratified subset indices for a given size and seed."""
    total = len(targets)
    if subset_size <= 0 or subset_size > total:
        raise ValueError(
            f"subset_size must be in [1, {total}], got {subset_size}."
        )
    if subset_size == total:
        return list(range(total))

    splitter = StratifiedShuffleSplit(
        n_splits=1,
        train_size=subset_size,
        random_state=seed,
    )
    indices = np.arange(total)
    targets_arr = np.asarray(targets)
    train_idx, _ = next(splitter.split(indices, targets_arr))
    return sorted(int(i) for i in train_idx)


def generate_or_load_splits(
    subset_sizes: Sequence[int] = SUBSET_SIZES,
    seeds: Sequence[int] = SEEDS,
    data_dir: Path | str = DATA_DIR,
    splits_path: Path | str = SPLITS_PATH,
    force_regenerate: bool = False,
) -> dict[str, dict[str, list[int]]]:
    """Generate deterministic stratified train splits and persist to JSON.

    If ``splits_path`` already exists and covers all requested ``(size, seed)``
    pairs (and ``force_regenerate`` is False), loads and returns the saved splits.
    """
    splits_file = Path(splits_path)
    splits_file.parent.mkdir(parents=True, exist_ok=True)

    if splits_file.exists() and not force_regenerate:
        with splits_file.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        splits = payload.get("splits", {})
        all_present = all(
            str(size) in splits and str(seed) in splits[str(size)]
            for size in subset_sizes
            for seed in seeds
        )
        if all_present:
            return splits
    else:
        splits = {}

    train_dataset, _ = load_cifar10_datasets(data_dir=data_dir, download=True)
    targets = train_dataset.targets

    class_counts_summary: dict[str, dict[str, dict[int, int]]] = {}
    for size in subset_sizes:
        size_key = str(size)
        if size_key not in splits:
            splits[size_key] = {}
        class_counts_summary[size_key] = {}
        for seed in seeds:
            seed_key = str(seed)
            if force_regenerate or seed_key not in splits[size_key]:
                idx = _compute_stratified_indices(targets, size, seed)
                splits[size_key][seed_key] = idx
            else:
                idx = splits[size_key][seed_key]
            counts = Counter(int(targets[i]) for i in idx)
            class_counts_summary[size_key][seed_key] = dict(sorted(counts.items()))

    payload = {
        "dataset": "CIFAR-10",
        "total_train_samples": len(targets),
        "subset_sizes": [int(s) for s in subset_sizes],
        "seeds": [int(s) for s in seeds],
        "stratified": True,
        "class_counts_sample": class_counts_summary.get(str(subset_sizes[0]), {}),
        "splits": splits,
    }
    with splits_file.open("w", encoding="utf-8") as f:
        json.dump(payload, f)
    return splits


def get_split_indices(
    subset_size: int,
    seed: int,
    data_dir: Path | str = DATA_DIR,
    splits_path: Path | str = SPLITS_PATH,
) -> list[int]:
    """Return the deterministic stratified training indices for (subset_size, seed)."""
    splits = generate_or_load_splits(
        subset_sizes=sorted(set(SUBSET_SIZES) | {subset_size}),
        seeds=sorted(set(SEEDS) | {seed}),
        data_dir=data_dir,
        splits_path=splits_path,
    )
    return splits[str(subset_size)][str(seed)]


def get_cifar10_loaders(
    subset_size: int,
    seed: int,
    batch_size: int = BATCH_SIZE,
    num_workers: int = DEFAULT_NUM_WORKERS,
    pin_memory: bool | None = None,
    data_dir: Path | str = DATA_DIR,
    splits_path: Path | str = SPLITS_PATH,
) -> tuple[DataLoader, DataLoader]:
    """Return normalized (train_loader, test_loader) for CIFAR-10 at (subset_size, seed)."""
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    train_dataset, test_dataset = load_cifar10_datasets(data_dir=data_dir, download=True)
    indices = get_split_indices(
        subset_size=subset_size,
        seed=seed,
        data_dir=data_dir,
        splits_path=splits_path,
    )
    train_subset = Subset(train_dataset, indices)

    generator = torch.Generator()
    generator.manual_seed(seed)

    loader_kwargs: dict = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True

    train_loader = DataLoader(
        train_subset,
        shuffle=True,
        generator=generator,
        **loader_kwargs,
    )
    test_loader = DataLoader(
        test_dataset,
        shuffle=False,
        **loader_kwargs,
    )
    return train_loader, test_loader
