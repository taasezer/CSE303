"""Benchmark runner for CIFAR-10 multi-dimensional complexity & energy experiments.

Executes 4 architectures (MLP, SmallCNN, MediumCNN, DeepCNN) x 5 training subset
sizes ([5000, 10000, 20000, 35000, 50000]) x 5 seeds ([42, 123, 456, 789, 2026]) = 100 runs,
with separate training and 10x repeated inference PhaseProfiler measurements,
incremental resumable CSV checkpointing, and representative power trace exports.
"""

from __future__ import annotations

import argparse
import csv
import gc
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from torch.utils.data import DataLoader, TensorDataset

from src.config import (
    BATCH_SIZE,
    COUNTRY_ISO_CODE,
    EPOCHS,
    INFERENCE_REPEATS,
    INPUT_SHAPE,
    LR,
    NUM_CLASSES,
    POWER_TRACES_DIR,
    RAW_RUNS_PATH,
    RESULTS_DIR,
    SEEDS,
    SUBSET_SIZES,
    ensure_project_dirs,
)
from src.data import generate_or_load_splits, get_split_indices, load_cifar10_datasets
from src.models import MODEL_NAMES, build_model, get_model_profile
from src.profiler import PhaseProfiler

CSV_FIELDNAMES: list[str] = [
    "model",
    "subset_size",
    "seed",
    "epochs",
    "batch_size",
    "lr",
    "device",
    "parameters",
    "trainable_parameters",
    "model_size_mb",
    "conv_linear_macs",
    "conv_linear_flops",
    "bn_macs",
    "bn_flops",
    "total_macs",
    "total_flops",
    "final_train_loss",
    "test_loss",
    "test_accuracy",
    "test_macro_precision",
    "test_macro_recall",
    "test_macro_f1",
    "test_macro_roc_auc",
    "train_wall_time_s",
    "train_baseline_ram_mb",
    "train_peak_ram_mb",
    "train_ram_delta_mb",
    "train_peak_vram_allocated_mb",
    "train_peak_vram_reserved_mb",
    "train_baseline_nvml_vram_mb",
    "train_peak_nvml_vram_mb",
    "train_nvml_vram_delta_mb",
    "train_nvml_sample_count",
    "train_mean_power_w",
    "train_time_weighted_power_w",
    "train_peak_power_w",
    "train_mean_gpu_util_pct",
    "train_energy_nvml_j",
    "train_energy_nvml_wh",
    "train_p_avg_times_t_j",
    "train_energy_validation_rel_diff_pct",
    "train_codecarbon_energy_kwh",
    "train_codecarbon_energy_wh",
    "train_codecarbon_energy_j",
    "train_codecarbon_co2_g",
    "train_codecarbon_cpu_energy_kwh",
    "train_codecarbon_gpu_energy_kwh",
    "train_codecarbon_ram_energy_kwh",
    "infer_repeats",
    "infer_test_samples_per_pass",
    "infer_total_samples",
    "infer_total_wall_time_s",
    "infer_wall_time_s",
    "infer_latency_ms_per_sample",
    "infer_throughput_samples_per_s",
    "infer_baseline_ram_mb",
    "infer_peak_ram_mb",
    "infer_ram_delta_mb",
    "infer_peak_vram_allocated_mb",
    "infer_peak_vram_reserved_mb",
    "infer_baseline_nvml_vram_mb",
    "infer_peak_nvml_vram_mb",
    "infer_nvml_vram_delta_mb",
    "infer_nvml_sample_count",
    "infer_mean_power_w",
    "infer_time_weighted_power_w",
    "infer_peak_power_w",
    "infer_mean_gpu_util_pct",
    "infer_total_energy_nvml_j",
    "infer_total_energy_nvml_wh",
    "infer_energy_nvml_j",
    "infer_energy_nvml_wh",
    "infer_energy_mj_per_sample",
    "infer_total_p_avg_times_t_j",
    "infer_energy_validation_rel_diff_pct",
    "infer_total_codecarbon_energy_kwh",
    "infer_total_codecarbon_energy_wh",
    "infer_total_codecarbon_energy_j",
    "infer_total_codecarbon_co2_g",
    "infer_codecarbon_energy_kwh",
    "infer_codecarbon_energy_wh",
    "infer_codecarbon_energy_j",
    "infer_codecarbon_co2_g",
    "infer_total_codecarbon_cpu_energy_kwh",
    "infer_total_codecarbon_gpu_energy_kwh",
    "infer_total_codecarbon_ram_energy_kwh",
    "timestamp_utc",
]


def set_seed(seed: int) -> None:
    """Enforce deterministic seeding across Python, NumPy, PyTorch, and cuDNN."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def warmup_cuda_context(device: torch.device, batch_size: int = 32) -> None:
    """Warm up CUDA and cuDNN kernels using a throwaway Conv/Linear step before timing."""
    if device.type != "cuda":
        return
    dummy_net = nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, padding=1),
        nn.BatchNorm2d(16),
        nn.ReLU(inplace=True),
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(),
        nn.Linear(16, NUM_CLASSES),
    ).to(device)
    x = torch.randn(batch_size, 3, 32, 32, device=device)
    y = torch.zeros(batch_size, dtype=torch.long, device=device)
    criterion = nn.CrossEntropyLoss()
    for _ in range(2):
        out = dummy_net(x)
        loss = criterion(out, y)
        loss.backward()
    torch.cuda.synchronize(device)
    del dummy_net, x, y, out, loss, criterion
    torch.cuda.empty_cache()


def warmup_model_inference(
    model: nn.Module,
    device: torch.device,
    batch_size: int = BATCH_SIZE,
) -> None:
    """Run one untimed eval forward pass so inference kernels are warm."""
    if device.type != "cuda":
        return
    was_training = model.training
    model.eval()
    dummy = torch.zeros((batch_size, 3, 32, 32), device=device)
    with torch.no_grad():
        _ = model(dummy)
    torch.cuda.synchronize(device)
    model.train(was_training)


def load_completed_keys(csv_path: Path) -> set[tuple[str, int, int]]:
    """Read already-completed (model, subset_size, seed) keys from an existing CSV."""
    if not csv_path.exists():
        return set()
    completed: set[tuple[str, int, int]] = set()
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                completed.add(
                    (row["model"], int(row["subset_size"]), int(row["seed"]))
                )
            except (KeyError, ValueError):
                continue
    return completed


def append_run_row(csv_path: Path, row: dict[str, Any]) -> None:
    """Append a single completed run row to CSV and flush immediately."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row[k] for k in CSV_FIELDNAMES})
        f.flush()


def materialize_cifar10_tensors() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pre-apply deterministic CIFAR-10 transform once into CPU tensors for fast GPU feeding.

    Uses src.data.load_cifar10_datasets() so preprocessing (ToTensor + Normalize)
    is bit-identical to the canonical dataset pipeline without per-epoch PIL overhead.
    """
    train_ds, test_ds = load_cifar10_datasets(download=True)
    x_train = torch.stack([train_ds[i][0] for i in range(len(train_ds))])
    y_train = torch.tensor(train_ds.targets, dtype=torch.long)
    x_test = torch.stack([test_ds[i][0] for i in range(len(test_ds))])
    y_test = torch.tensor(test_ds.targets, dtype=torch.long)
    return x_train, y_train, x_test, y_test


def build_fast_loaders(
    x_train_all: torch.Tensor,
    y_train_all: torch.Tensor,
    x_test_all: torch.Tensor,
    y_test_all: torch.Tensor,
    subset_size: int,
    seed: int,
    batch_size: int = BATCH_SIZE,
    pin_memory: bool = True,
) -> tuple[DataLoader, DataLoader]:
    """Build deterministic (train_loader, test_loader) from pre-normalized tensors."""
    indices = get_split_indices(subset_size=subset_size, seed=seed)
    idx_tensor = torch.tensor(indices, dtype=torch.long)
    train_subset = TensorDataset(x_train_all[idx_tensor], y_train_all[idx_tensor])
    test_dataset = TensorDataset(x_test_all, y_test_all)

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=pin_memory,
    )
    return train_loader, test_loader


def run_single_experiment(
    model_name: str,
    subset_size: int,
    seed: int,
    device: torch.device,
    model_profile: dict[str, Any],
    x_train_all: torch.Tensor,
    y_train_all: torch.Tensor,
    test_loader: DataLoader,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    lr: float = LR,
    infer_repeats: int = INFERENCE_REPEATS,
    trace_dir: Path | None = None,
    save_trace: bool = False,
) -> dict[str, Any]:
    """Train and evaluate one (model, subset_size, seed) configuration with full profiling."""
    set_seed(seed)

    train_loader, _ = build_fast_loaders(
        x_train_all=x_train_all,
        y_train_all=y_train_all,
        x_test_all=x_train_all[:1],  # unused
        y_test_all=y_train_all[:1],  # unused
        subset_size=subset_size,
        seed=seed,
        batch_size=batch_size,
        pin_memory=(device.type == "cuda"),
    )

    model = build_model(model_name, num_classes=NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    non_blocking = device.type == "cuda"
    warmup_cuda_context(device, batch_size=min(batch_size, 32))

    # --- Phase 1: Training ---
    final_train_loss = 0.0
    train_phase = f"train_{model_name}_n{subset_size}_s{seed}"
    with PhaseProfiler(
        train_phase,
        device=device,
        country_iso_code=COUNTRY_ISO_CODE,
        enable_codecarbon=True,
    ) as train_prof:
        model.train()
        for _epoch in range(epochs):
            running_loss = 0.0
            total_samples = 0
            for images, targets in train_loader:
                images = images.to(device, non_blocking=non_blocking)
                targets = targets.to(device, non_blocking=non_blocking)

                optimizer.zero_grad(set_to_none=True)
                logits = model(images)
                loss = criterion(logits, targets)
                loss.backward()
                optimizer.step()

                bs = targets.size(0)
                running_loss += float(loss.item()) * bs
                total_samples += bs
            scheduler.step()
            final_train_loss = running_loss / max(total_samples, 1)

    train_m = train_prof.metrics
    if save_trace and trace_dir is not None:
        train_prof.save_power_trace(
            trace_dir / f"{model_name}_n{subset_size}_s{seed}_train.csv"
        )

    # Clear training optimizer buffers/cache before isolated inference profiling
    del optimizer, scheduler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # --- Phase 2: Inference (10x repeated over 10,000 test images) ---
    warmup_model_inference(model, device=device, batch_size=batch_size)
    collected_logits: list[torch.Tensor] = []
    collected_targets: list[torch.Tensor] = []
    test_loss_sum = 0.0
    test_samples_per_pass = 0

    infer_phase = f"infer_{model_name}_n{subset_size}_s{seed}"
    with PhaseProfiler(
        infer_phase,
        device=device,
        country_iso_code=COUNTRY_ISO_CODE,
        enable_codecarbon=True,
    ) as infer_prof:
        model.eval()
        with torch.no_grad():
            for rep in range(infer_repeats):
                for images, targets in test_loader:
                    images = images.to(device, non_blocking=non_blocking)
                    logits = model(images)
                    if rep == 0:
                        targets_dev = targets.to(device, non_blocking=non_blocking)
                        batch_loss = criterion(logits, targets_dev)
                        bs = targets.size(0)
                        test_loss_sum += float(batch_loss.item()) * bs
                        test_samples_per_pass += bs
                        collected_logits.append(logits.detach().cpu())
                        collected_targets.append(targets.detach().cpu())

    infer_m = infer_prof.metrics
    if save_trace and trace_dir is not None:
        infer_prof.save_power_trace(
            trace_dir / f"{model_name}_n{subset_size}_s{seed}_infer.csv"
        )

    # --- Classification Metrics (computed outside PhaseProfiler) ---
    all_logits = torch.cat(collected_logits, dim=0)
    y_true = torch.cat(collected_targets, dim=0).numpy()
    y_probs = torch.softmax(all_logits, dim=1).numpy()
    y_pred = np.argmax(y_probs, axis=1)

    test_loss = test_loss_sum / max(test_samples_per_pass, 1)
    test_acc = float(accuracy_score(y_true, y_pred))
    test_prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    test_rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    test_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    test_roc_auc = float(roc_auc_score(y_true, y_probs, multi_class="ovr", average="macro"))

    total_infer_samples = test_samples_per_pass * infer_repeats
    norm_factor = float(infer_repeats)

    row: dict[str, Any] = {
        "model": model_name,
        "subset_size": int(subset_size),
        "seed": int(seed),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "device": str(device),
        "parameters": int(model_profile["parameters"]),
        "trainable_parameters": int(model_profile["trainable_parameters"]),
        "model_size_mb": float(model_profile["size_mb"]),
        "conv_linear_macs": int(model_profile["conv_linear_macs"]),
        "conv_linear_flops": int(model_profile["conv_linear_flops"]),
        "bn_macs": int(model_profile["bn_macs"]),
        "bn_flops": int(model_profile["bn_flops"]),
        "total_macs": int(model_profile["macs"]),
        "total_flops": int(model_profile["flops"]),
        "final_train_loss": float(final_train_loss),
        "test_loss": float(test_loss),
        "test_accuracy": test_acc,
        "test_macro_precision": test_prec,
        "test_macro_recall": test_rec,
        "test_macro_f1": test_f1,
        "test_macro_roc_auc": test_roc_auc,
        # Training Phase
        "train_wall_time_s": float(train_m.wall_time_s),
        "train_baseline_ram_mb": float(train_m.baseline_ram_mb),
        "train_peak_ram_mb": float(train_m.peak_ram_mb),
        "train_ram_delta_mb": float(train_m.ram_delta_mb),
        "train_peak_vram_allocated_mb": float(train_m.peak_vram_allocated_mb),
        "train_peak_vram_reserved_mb": float(train_m.peak_vram_reserved_mb),
        "train_baseline_nvml_vram_mb": float(train_m.baseline_nvml_vram_mb),
        "train_peak_nvml_vram_mb": float(train_m.peak_nvml_vram_mb),
        "train_nvml_vram_delta_mb": float(train_m.nvml_vram_delta_mb),
        "train_nvml_sample_count": int(train_m.nvml_sample_count),
        "train_mean_power_w": float(train_m.mean_power_w),
        "train_time_weighted_power_w": float(train_m.time_weighted_power_w),
        "train_peak_power_w": float(train_m.peak_power_w),
        "train_mean_gpu_util_pct": float(train_m.mean_gpu_util_pct),
        "train_energy_nvml_j": float(train_m.energy_nvml_j),
        "train_energy_nvml_wh": float(train_m.energy_nvml_wh),
        "train_p_avg_times_t_j": float(train_m.p_avg_times_t_j),
        "train_energy_validation_rel_diff_pct": float(
            train_m.energy_validation_rel_diff_pct
        ),
        "train_codecarbon_energy_kwh": float(train_m.codecarbon_energy_kwh),
        "train_codecarbon_energy_wh": float(train_m.codecarbon_energy_wh),
        "train_codecarbon_energy_j": float(train_m.codecarbon_energy_j),
        "train_codecarbon_co2_g": float(train_m.codecarbon_co2_g),
        "train_codecarbon_cpu_energy_kwh": float(train_m.codecarbon_cpu_energy_kwh),
        "train_codecarbon_gpu_energy_kwh": float(train_m.codecarbon_gpu_energy_kwh),
        "train_codecarbon_ram_energy_kwh": float(train_m.codecarbon_ram_energy_kwh),
        # Inference Phase (10-pass totals + normalized 1-pass & per-sample)
        "infer_repeats": int(infer_repeats),
        "infer_test_samples_per_pass": int(test_samples_per_pass),
        "infer_total_samples": int(total_infer_samples),
        "infer_total_wall_time_s": float(infer_m.wall_time_s),
        "infer_wall_time_s": float(infer_m.wall_time_s / norm_factor),
        "infer_latency_ms_per_sample": float(
            (infer_m.wall_time_s / max(total_infer_samples, 1)) * 1000.0
        ),
        "infer_throughput_samples_per_s": float(
            total_infer_samples / max(infer_m.wall_time_s, 1e-9)
        ),
        "infer_baseline_ram_mb": float(infer_m.baseline_ram_mb),
        "infer_peak_ram_mb": float(infer_m.peak_ram_mb),
        "infer_ram_delta_mb": float(infer_m.ram_delta_mb),
        "infer_peak_vram_allocated_mb": float(infer_m.peak_vram_allocated_mb),
        "infer_peak_vram_reserved_mb": float(infer_m.peak_vram_reserved_mb),
        "infer_baseline_nvml_vram_mb": float(infer_m.baseline_nvml_vram_mb),
        "infer_peak_nvml_vram_mb": float(infer_m.peak_nvml_vram_mb),
        "infer_nvml_vram_delta_mb": float(infer_m.nvml_vram_delta_mb),
        "infer_nvml_sample_count": int(infer_m.nvml_sample_count),
        "infer_mean_power_w": float(infer_m.mean_power_w),
        "infer_time_weighted_power_w": float(infer_m.time_weighted_power_w),
        "infer_peak_power_w": float(infer_m.peak_power_w),
        "infer_mean_gpu_util_pct": float(infer_m.mean_gpu_util_pct),
        "infer_total_energy_nvml_j": float(infer_m.energy_nvml_j),
        "infer_total_energy_nvml_wh": float(infer_m.energy_nvml_wh),
        "infer_energy_nvml_j": float(infer_m.energy_nvml_j / norm_factor),
        "infer_energy_nvml_wh": float(infer_m.energy_nvml_wh / norm_factor),
        "infer_energy_mj_per_sample": float(
            (infer_m.energy_nvml_j / max(total_infer_samples, 1)) * 1000.0
        ),
        "infer_total_p_avg_times_t_j": float(infer_m.p_avg_times_t_j),
        "infer_energy_validation_rel_diff_pct": float(
            infer_m.energy_validation_rel_diff_pct
        ),
        "infer_total_codecarbon_energy_kwh": float(infer_m.codecarbon_energy_kwh),
        "infer_total_codecarbon_energy_wh": float(infer_m.codecarbon_energy_wh),
        "infer_total_codecarbon_energy_j": float(infer_m.codecarbon_energy_j),
        "infer_total_codecarbon_co2_g": float(infer_m.codecarbon_co2_g),
        "infer_codecarbon_energy_kwh": float(
            infer_m.codecarbon_energy_kwh / norm_factor
        ),
        "infer_codecarbon_energy_wh": float(
            infer_m.codecarbon_energy_wh / norm_factor
        ),
        "infer_codecarbon_energy_j": float(infer_m.codecarbon_energy_j / norm_factor),
        "infer_codecarbon_co2_g": float(infer_m.codecarbon_co2_g / norm_factor),
        "infer_total_codecarbon_cpu_energy_kwh": float(
            infer_m.codecarbon_cpu_energy_kwh
        ),
        "infer_total_codecarbon_gpu_energy_kwh": float(
            infer_m.codecarbon_gpu_energy_kwh
        ),
        "infer_total_codecarbon_ram_energy_kwh": float(
            infer_m.codecarbon_ram_energy_kwh
        ),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    del model, train_loader, all_logits, collected_logits, collected_targets
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return row


def run_benchmark(
    models: Sequence[str],
    sizes: Sequence[int],
    seeds: Sequence[int],
    output_csv: Path,
    trace_dir: Path,
    overwrite: bool = False,
    dry_run: bool = False,
) -> None:
    """Execute the configured benchmark sweep with incremental checkpointing."""
    ensure_project_dirs()
    trace_dir.mkdir(parents=True, exist_ok=True)

    if overwrite and output_csv.exists():
        output_csv.unlink()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for this benchmark, but torch.cuda.is_available() is False.")
    device = torch.device("cuda:0")

    # Pre-ensure stratified splits exist once before timing any run
    generate_or_load_splits(subset_sizes=SUBSET_SIZES, seeds=SEEDS)
    t_mat = time.perf_counter()
    x_train_all, y_train_all, x_test_all, y_test_all = materialize_cifar10_tensors()
    test_loader = DataLoader(
        TensorDataset(x_test_all, y_test_all),
        batch_size=BATCH_SIZE,
        shuffle=False,
        pin_memory=True,
    )
    print(
        f"Materialized CIFAR-10 tensors in {time.perf_counter() - t_mat:.2f}s "
        f"(train={tuple(x_train_all.shape)}, test={tuple(x_test_all.shape)}).",
        flush=True,
    )

    profiles = {
        name: get_model_profile(name, num_classes=NUM_CLASSES, input_shape=INPUT_SHAPE)
        for name in models
    }

    completed = load_completed_keys(output_csv)
    schedule: list[tuple[str, int, int]] = [
        (m, int(n), int(s))
        for m in models
        for n in sizes
        for s in seeds
    ]
    total_runs = len(schedule)
    print(
        f"Starting {'DRY-RUN' if dry_run else 'FULL BENCHMARK'} on {device} "
        f"({torch.cuda.get_device_name(device)}): {total_runs} planned runs, "
        f"{len(completed)} already completed.",
        flush=True,
    )

    t_bench_start = time.perf_counter()
    executed = 0

    for idx, (model_name, subset_size, seed) in enumerate(schedule, start=1):
        key = (model_name, subset_size, seed)
        if key in completed:
            print(f"[{idx}/{total_runs}] SKIP {key} (already in {output_csv.name})", flush=True)
            continue

        save_trace = (seed == 42 and subset_size == 50000) or (
            dry_run and seed == 42 and subset_size == 5000
        )

        row = run_single_experiment(
            model_name=model_name,
            subset_size=subset_size,
            seed=seed,
            device=device,
            model_profile=profiles[model_name],
            x_train_all=x_train_all,
            y_train_all=y_train_all,
            test_loader=test_loader,
            trace_dir=trace_dir,
            save_trace=save_trace,
        )
        append_run_row(output_csv, row)
        completed.add(key)
        executed += 1

        print(
            f"[{idx}/{total_runs}] {model_name:9s} n={subset_size:5d} s={seed:4d} | "
            f"acc={row['test_accuracy']*100:5.2f}% f1={row['test_macro_f1']*100:5.2f}% | "
            f"train={row['train_wall_time_s']:5.2f}s ({row['train_energy_nvml_j']:6.1f}J, "
            f"{row['train_mean_power_w']:4.1f}W, VRAM={row['train_peak_vram_allocated_mb']:5.1f}MB) | "
            f"infer10x={row['infer_total_wall_time_s']:4.2f}s ({row['infer_latency_ms_per_sample']:.4f}ms/img, "
            f"1x={row['infer_energy_nvml_j']:.2f}J)",
            flush=True,
        )

    elapsed = time.perf_counter() - t_bench_start
    print(
        f"Completed {executed} new runs in {elapsed:.2f}s. Output saved to {output_csv}",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run CIFAR-10 4-architecture scaling & energy benchmarks."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run 1-seed (42) dry run across all 4 models at n=5000 into results/dry_run.csv.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(MODEL_NAMES),
        choices=list(MODEL_NAMES),
        help="Subset of models to run.",
    )
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=list(SUBSET_SIZES),
        help="Training subset sizes to run.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=list(SEEDS),
        help="Random seeds to run.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional custom output CSV path.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete existing output CSV and run from scratch.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.dry_run:
        output_csv = args.output or (RESULTS_DIR / "dry_run.csv")
        trace_dir = POWER_TRACES_DIR / "dry_run"
        run_benchmark(
            models=args.models,
            sizes=[5000],
            seeds=[42],
            output_csv=output_csv,
            trace_dir=trace_dir,
            overwrite=True,
            dry_run=True,
        )
    else:
        output_csv = args.output or RAW_RUNS_PATH
        run_benchmark(
            models=args.models,
            sizes=args.sizes,
            seeds=args.seeds,
            output_csv=output_csv,
            trace_dir=POWER_TRACES_DIR,
            overwrite=args.overwrite,
            dry_run=False,
        )


if __name__ == "__main__":
    main()
