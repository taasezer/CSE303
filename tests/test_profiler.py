"""Tests for PhaseProfiler hardware telemetry, NVML energy integration, and CodeCarbon."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from src.config import PROJECT_ROOT
from src.profiler import PhaseProfiler


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for NVML profiler test")
def test_phase_profiler_cuda_nvml_ram_vram_and_codecarbon(tmp_path: Path) -> None:
    device = torch.device("cuda:0")
    model = nn.Sequential(
        nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(64),
        nn.ReLU(inplace=True),
        nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(128),
        nn.ReLU(inplace=True),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(128, 10),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    x = torch.randn(128, 3, 32, 32, device=device)
    y = torch.randint(0, 10, (128,), device=device)

    # Warmup outside profiler
    _ = model(x)
    torch.cuda.synchronize(device)

    with PhaseProfiler("pytest_cuda_smoke", device=device, enable_codecarbon=True) as prof:
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 1.0:
            optimizer.zero_grad(set_to_none=True)
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()

    m = prof.metrics
    assert m.wall_time_s >= 0.9
    assert m.peak_ram_mb > 0.0
    assert m.peak_vram_allocated_mb > 0.0
    assert m.peak_vram_reserved_mb >= m.peak_vram_allocated_mb

    assert m.nvml_sample_count >= 10
    assert len(prof.power_trace) == m.nvml_sample_count
    assert m.mean_power_w > 0.0
    assert m.energy_nvml_j > 0.0
    assert m.energy_nvml_wh > 0.0

    rel_diff = abs(m.energy_nvml_j - m.p_avg_times_t_j) / m.energy_nvml_j
    assert rel_diff < 0.05, f"NVML E vs P_avg*T relative diff too large: {rel_diff:.4f}"

    assert m.codecarbon_energy_j > 0.0
    assert m.codecarbon_co2_g >= 0.0

    csv_path = prof.save_power_trace(tmp_path / "trace.csv")
    json_path = prof.save_power_trace(tmp_path / "trace.json")
    assert csv_path.exists() and csv_path.stat().st_size > 0
    assert json_path.exists() and json_path.stat().st_size > 0

    leftover_emissions = list(PROJECT_ROOT.glob("emissions*.csv"))
    assert leftover_emissions == [], f"Unexpected emissions files: {leftover_emissions}"
