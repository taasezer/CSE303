"""Tests for deterministic CIFAR-10 splits and normalized DataLoaders."""

from __future__ import annotations

import json
from collections import Counter

import torch

from src.config import SEEDS, SPLITS_PATH, SUBSET_SIZES
from src.data import get_cifar10_loaders, load_cifar10_datasets


def test_splits_json_completeness_stratification_and_bounds() -> None:
    assert SPLITS_PATH.exists(), f"Missing splits file: {SPLITS_PATH}"
    with SPLITS_PATH.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    splits = payload["splits"]
    train_ds, _ = load_cifar10_datasets(download=False)
    targets = train_ds.targets
    n_total = len(targets)
    assert n_total == 50000

    assert len(splits) == len(SUBSET_SIZES)
    pair_count = 0
    for size in SUBSET_SIZES:
        size_key = str(size)
        assert size_key in splits
        expected_per_class = size // 10
        for seed in SEEDS:
            seed_key = str(seed)
            assert seed_key in splits[size_key]
            idx = splits[size_key][seed_key]
            pair_count += 1

            assert len(idx) == size
            assert len(set(idx)) == size, f"Duplicate indices in ({size}, {seed})"
            assert min(idx) >= 0 and max(idx) < n_total

            class_counts = Counter(int(targets[i]) for i in idx)
            assert len(class_counts) == 10
            assert all(c == expected_per_class for c in class_counts.values()), (
                f"Stratification mismatch for ({size}, {seed}): {dict(class_counts)}"
            )

    assert pair_count == 25


def test_cifar10_loaders_shape_normalization_and_determinism() -> None:
    train_loader_a, test_loader = get_cifar10_loaders(subset_size=5000, seed=42, batch_size=128)
    train_loader_b, _ = get_cifar10_loaders(subset_size=5000, seed=42, batch_size=128)

    assert len(train_loader_a.dataset) == 5000
    assert len(test_loader.dataset) == 10000

    xa, ya = next(iter(train_loader_a))
    xb, yb = next(iter(train_loader_b))
    xt, yt = next(iter(test_loader))

    assert xa.shape == (128, 3, 32, 32)
    assert ya.shape == (128,)
    assert xt.shape == (128, 3, 32, 32)
    assert yt.shape == (128,)

    # Normalized CIFAR-10 tensors span outside [0, 1]
    assert xa.min().item() < -0.5
    assert xa.max().item() > 1.5
    assert int(ya.min().item()) >= 0 and int(ya.max().item()) <= 9

    assert torch.equal(xa, xb)
    assert torch.equal(ya, yb)
