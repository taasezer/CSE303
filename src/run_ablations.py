"""Green AI ablation runner: FP16 Mixed Precision (AMP) and CPU vs. GPU inference.

Generates:
    1. results/ablation_amp.csv:
       MediumCNN and DeepCNN at n=50,000 across all 5 seeds using FP16 AMP
       (torch.amp.autocast + GradScaler) for training and 10x repeated inference.
    2. results/ablation_cpu_vs_gpu.csv:
       All 4 models (MLP, SmallCNN, MediumCNN, DeepCNN) across all 5 seeds for
       CPU-only inference (10,000 normalized CIFAR-10 test images) for direct
       comparison against the GPU FP32 baseline in results/raw_runs.csv.

Strictly leaves results/raw_runs.csv untouched.
"""

from __future__ import annotations

import argparse
import csv
import gc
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
    RESULTS_DIR,
    SEEDS,
    SUBSET_SIZES,
    ensure_project_dirs,
)
from src.data import generate_or_load_splits
from src.models import MODEL_NAMES, build_model, get_model_profile
from src.profiler import PhaseProfiler
from src.run_experiments import (
    CSV_FIELDNAMES,
    build_fast_loaders,
    materialize_cifar10_tensors,
    set_seed,
)

AMP_CSV_PATH: Path = RESULTS_DIR / "ablation_amp.csv"
CPU_CSV_PATH: Path = RESULTS_DIR / "ablation_cpu_vs_gpu.csv"

AMP_MODELS: tuple[str, ...] = ("MediumCNN", "DeepCNN")
AMP_SUBSET_SIZE: int = 50000
AMP_FIELDNAMES: list[str] = [*CSV_FIELDNAMES, "precision"]

CPU_REPEATS_BY_MODEL: dict[str, int] = {
    "MLP": 5,
    "SmallCNN": 5,
    "MediumCNN": 1,
    "DeepCNN": 1,
}

CPU_FIELDNAMES: list[str] = [
    "model",
    "seed",
    "device",
    "weights_mode",
    "infer_repeats",
    "infer_test_samples_per_pass",
    "infer_total_samples",
    "infer_total_wall_time_s",
    "infer_1x_wall_time_s",
    "infer_ms_per_sample",
    "infer_samples_per_sec",
    "infer_baseline_ram_mb",
    "infer_peak_ram_mb",
    "infer_ram_delta_mb",
    "infer_total_codecarbon_energy_j",
    "infer_total_codecarbon_energy_wh",
    "infer_total_codecarbon_co2_g",
    "infer_1x_codecarbon_energy_j",
    "infer_1x_codecarbon_energy_wh",
    "infer_1x_codecarbon_co2_g",
    "infer_1x_codecarbon_cpu_energy_j",
    "infer_1x_codecarbon_ram_energy_j",
    "timestamp_utc",
]


def _load_completed_keys(csv_path: Path, key_fields: tuple[str, ...]) -> set[tuple[str, ...]]:
    """Read completed key tuples from an existing ablation CSV."""
    if not csv_path.exists():
        return set()
    completed: set[tuple[str, ...]] = set()
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                completed.add(tuple(str(row[k]) for k in key_fields))
            except KeyError:
                continue
    return completed


def _append_row(csv_path: Path, fieldnames: list[str], row: dict[str, Any]) -> None:
    """Append a single row to CSV and flush immediately."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row[k] for k in fieldnames})
        f.flush()


def _warmup_cuda_amp(device: torch.device, batch_size: int = 32) -> None:
    """Warm up CUDA/cuDNN FP16 AMP kernels using a throwaway model before timing."""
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
    scaler = torch.amp.GradScaler("cuda")
    for _ in range(2):
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            out = dummy_net(x)
            loss = criterion(out, y)
        scaler.scale(loss).backward()
    torch.cuda.synchronize(device)
    del dummy_net, x, y, out, loss, criterion, scaler
    torch.cuda.empty_cache()


def _warmup_inference(
    model: nn.Module,
    device: torch.device,
    batch_size: int = BATCH_SIZE,
    use_amp: bool = False,
) -> None:
    """Run one untimed eval pass so kernels and caches are warm."""
    was_training = model.training
    model.eval()
    dummy = torch.zeros((batch_size, 3, 32, 32), device=device)
    with torch.no_grad():
        if use_amp and device.type == "cuda":
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                _ = model(dummy)
        else:
            _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    model.train(was_training)


def run_single_amp_experiment(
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
) -> dict[str, Any]:
    """Run one FP16 AMP training + 10x AMP inference experiment on CUDA."""
    set_seed(seed)

    train_loader, _ = build_fast_loaders(
        x_train_all=x_train_all,
        y_train_all=y_train_all,
        x_test_all=x_train_all[:1],
        y_test_all=y_train_all[:1],
        subset_size=subset_size,
        seed=seed,
        batch_size=batch_size,
        pin_memory=True,
    )

    model = build_model(model_name, num_classes=NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda")

    _warmup_cuda_amp(device, batch_size=min(batch_size, 32))

    # --- Phase 1: FP16 AMP Training ---
    final_train_loss = 0.0
    train_phase = f"amp_train_{model_name}_n{subset_size}_s{seed}"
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
                images = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    logits = model(images)
                    loss = criterion(logits, targets)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                bs = targets.size(0)
                running_loss += float(loss.item()) * bs
                total_samples += bs
            scheduler.step()
            final_train_loss = running_loss / max(total_samples, 1)

    train_m = train_prof.metrics

    del optimizer, scheduler, scaler
    gc.collect()
    torch.cuda.empty_cache()

    # --- Phase 2: FP16 AMP Inference (10x repeated over 10,000 test images) ---
    _warmup_inference(model, device=device, batch_size=batch_size, use_amp=True)
    collected_logits: list[torch.Tensor] = []
    collected_targets: list[torch.Tensor] = []
    test_loss_sum = 0.0
    test_samples_per_pass = 0

    infer_phase = f"amp_infer_{model_name}_n{subset_size}_s{seed}"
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
                    images = images.to(device, non_blocking=True)
                    with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                        logits = model(images)
                    if rep == 0:
                        targets_dev = targets.to(device, non_blocking=True)
                        logits_fp32 = logits.float()
                        batch_loss = criterion(logits_fp32, targets_dev)
                        bs = targets.size(0)
                        test_loss_sum += float(batch_loss.item()) * bs
                        test_samples_per_pass += bs
                        collected_logits.append(logits_fp32.detach().cpu())
                        collected_targets.append(targets.detach().cpu())

    infer_m = infer_prof.metrics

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
        "precision": "fp16_amp",
    }

    del model, train_loader, all_logits, collected_logits, collected_targets
    gc.collect()
    torch.cuda.empty_cache()
    return row


def run_single_cpu_inference(
    model_name: str,
    seed: int,
    test_loader_cpu: DataLoader,
    repeats: int,
) -> dict[str, Any]:
    """Run one CPU-only FP32 inference pass (repeated `repeats` times) with PhaseProfiler."""
    set_seed(seed)
    cpu_device = torch.device("cpu")
    model = build_model(model_name, num_classes=NUM_CLASSES).to(cpu_device)
    model.eval()

    _warmup_inference(model, device=cpu_device, batch_size=BATCH_SIZE, use_amp=False)

    total_samples = 0
    samples_per_pass = 0
    phase_name = f"cpu_infer_{model_name}_s{seed}"
    with PhaseProfiler(
        phase_name,
        device=cpu_device,
        country_iso_code=COUNTRY_ISO_CODE,
        enable_codecarbon=True,
    ) as cpu_prof:
        with torch.no_grad():
            for rep in range(repeats):
                pass_samples = 0
                for images, _targets in test_loader_cpu:
                    _ = model(images)
                    pass_samples += images.size(0)
                if rep == 0:
                    samples_per_pass = pass_samples
                total_samples += pass_samples

    m = cpu_prof.metrics
    norm_factor = float(repeats)

    row: dict[str, Any] = {
        "model": model_name,
        "seed": int(seed),
        "device": "cpu",
        "weights_mode": "seeded_fp32",
        "infer_repeats": int(repeats),
        "infer_test_samples_per_pass": int(samples_per_pass),
        "infer_total_samples": int(total_samples),
        "infer_total_wall_time_s": float(m.wall_time_s),
        "infer_1x_wall_time_s": float(m.wall_time_s / norm_factor),
        "infer_ms_per_sample": float((m.wall_time_s / max(total_samples, 1)) * 1000.0),
        "infer_samples_per_sec": float(total_samples / max(m.wall_time_s, 1e-9)),
        "infer_baseline_ram_mb": float(m.baseline_ram_mb),
        "infer_peak_ram_mb": float(m.peak_ram_mb),
        "infer_ram_delta_mb": float(m.ram_delta_mb),
        "infer_total_codecarbon_energy_j": float(m.codecarbon_energy_j),
        "infer_total_codecarbon_energy_wh": float(m.codecarbon_energy_wh),
        "infer_total_codecarbon_co2_g": float(m.codecarbon_co2_g),
        "infer_1x_codecarbon_energy_j": float(m.codecarbon_energy_j / norm_factor),
        "infer_1x_codecarbon_energy_wh": float(m.codecarbon_energy_wh / norm_factor),
        "infer_1x_codecarbon_co2_g": float(m.codecarbon_co2_g / norm_factor),
        "infer_1x_codecarbon_cpu_energy_j": float(
            m.codecarbon_cpu_energy_kwh * 3_600_000.0 / norm_factor
        ),
        "infer_1x_codecarbon_ram_energy_j": float(
            m.codecarbon_ram_energy_kwh * 3_600_000.0 / norm_factor
        ),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    del model
    gc.collect()
    return row


def run_amp_ablation(
    models: Sequence[str] = AMP_MODELS,
    seeds: Sequence[int] = SEEDS,
    output_csv: Path = AMP_CSV_PATH,
    overwrite: bool = False,
) -> None:
    """Execute Part A: FP16 AMP training & inference ablation at n=50,000."""
    if overwrite and output_csv.exists():
        output_csv.unlink()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for AMP ablation.")
    device = torch.device("cuda:0")

    generate_or_load_splits(subset_sizes=SUBSET_SIZES, seeds=SEEDS)
    x_train_all, y_train_all, x_test_all, y_test_all = materialize_cifar10_tensors()
    test_loader = DataLoader(
        TensorDataset(x_test_all, y_test_all),
        batch_size=BATCH_SIZE,
        shuffle=False,
        pin_memory=True,
    )

    profiles = {
        name: get_model_profile(name, num_classes=NUM_CLASSES, input_shape=INPUT_SHAPE)
        for name in models
    }
    completed = _load_completed_keys(output_csv, ("model", "subset_size", "seed", "precision"))
    schedule = [(m, AMP_SUBSET_SIZE, int(s)) for m in models for s in seeds]

    print(
        f"Starting FP16 AMP Ablation on {device} ({torch.cuda.get_device_name(device)}): "
        f"{len(schedule)} runs, {len(completed)} already completed.",
        flush=True,
    )
    t0 = time.perf_counter()
    for idx, (model_name, subset_size, seed) in enumerate(schedule, start=1):
        key = (model_name, str(subset_size), str(seed), "fp16_amp")
        if key in completed:
            print(f"[AMP {idx}/{len(schedule)}] SKIP {key}", flush=True)
            continue

        row = run_single_amp_experiment(
            model_name=model_name,
            subset_size=subset_size,
            seed=seed,
            device=device,
            model_profile=profiles[model_name],
            x_train_all=x_train_all,
            y_train_all=y_train_all,
            test_loader=test_loader,
        )
        _append_row(output_csv, AMP_FIELDNAMES, row)
        completed.add(key)
        print(
            f"[AMP {idx}/{len(schedule)}] {model_name:9s} n={subset_size} s={seed:4d} | "
            f"acc={row['test_accuracy']*100:5.2f}% f1={row['test_macro_f1']*100:5.2f}% | "
            f"train={row['train_wall_time_s']:5.2f}s ({row['train_energy_nvml_j']:6.1f}J, "
            f"VRAM={row['train_peak_vram_allocated_mb']:5.1f}MB) | "
            f"infer10x={row['infer_total_wall_time_s']:4.2f}s (1x={row['infer_energy_nvml_j']:.2f}J)",
            flush=True,
        )
    print(f"FP16 AMP Ablation finished in {time.perf_counter() - t0:.2f}s -> {output_csv}", flush=True)


def run_cpu_ablation(
    models: Sequence[str] = MODEL_NAMES,
    seeds: Sequence[int] = SEEDS,
    output_csv: Path = CPU_CSV_PATH,
    overwrite: bool = False,
) -> None:
    """Execute Part B: CPU-only inference comparison across all 4 models x 5 seeds."""
    if overwrite and output_csv.exists():
        output_csv.unlink()

    _, _, x_test_all, y_test_all = materialize_cifar10_tensors()
    test_loader_cpu = DataLoader(
        TensorDataset(x_test_all, y_test_all),
        batch_size=BATCH_SIZE,
        shuffle=False,
        pin_memory=False,
    )

    completed = _load_completed_keys(output_csv, ("model", "seed"))
    schedule = [(m, int(s)) for m in models for s in seeds]

    print(
        f"Starting CPU Inference Ablation on CPU: {len(schedule)} runs, "
        f"{len(completed)} already completed.",
        flush=True,
    )
    t0 = time.perf_counter()
    for idx, (model_name, seed) in enumerate(schedule, start=1):
        key = (model_name, str(seed))
        if key in completed:
            print(f"[CPU {idx}/{len(schedule)}] SKIP {key}", flush=True)
            continue

        repeats = CPU_REPEATS_BY_MODEL[model_name]
        row = run_single_cpu_inference(
            model_name=model_name,
            seed=seed,
            test_loader_cpu=test_loader_cpu,
            repeats=repeats,
        )
        _append_row(output_csv, CPU_FIELDNAMES, row)
        completed.add(key)
        print(
            f"[CPU {idx}/{len(schedule)}] {model_name:9s} s={seed:4d} (rep={repeats}) | "
            f"1x_time={row['infer_1x_wall_time_s']:.3f}s ({row['infer_ms_per_sample']:.4f}ms/img, "
            f"{row['infer_samples_per_sec']:.0f} img/s) | "
            f"RAM={row['infer_peak_ram_mb']:.1f}MB | "
            f"CC_1x={row['infer_1x_codecarbon_energy_j']:.2f}J ({row['infer_1x_codecarbon_co2_g']:.5f}g)",
            flush=True,
        )
    print(f"CPU Inference Ablation finished in {time.perf_counter() - t0:.2f}s -> {output_csv}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run FP16 AMP and CPU-vs-GPU inference ablations."
    )
    parser.add_argument(
        "--skip-amp",
        action="store_true",
        help="Skip Part A (FP16 AMP ablation).",
    )
    parser.add_argument(
        "--skip-cpu",
        action="store_true",
        help="Skip Part B (CPU inference ablation).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing ablation CSVs instead of resuming.",
    )
    return parser.parse_args()


def main() -> None:
    ensure_project_dirs()
    args = parse_args()
    if not args.skip_amp:
        run_amp_ablation(overwrite=args.overwrite)
    if not args.skip_cpu:
        run_cpu_ablation(overwrite=args.overwrite)


if __name__ == "__main__":
    main()
