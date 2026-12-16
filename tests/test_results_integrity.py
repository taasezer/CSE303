"""Integrity tests for environment metadata, raw benchmark CSV, summary tables, and ablations."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.config import (
    ENV_INFO_PATH,
    RAW_RUNS_PATH,
    RESULTS_DIR,
    SEEDS,
    SUBSET_SIZES,
    SUMMARY_TABLES_DIR,
)
from src.models import MODEL_NAMES


def test_environment_json_valid() -> None:
    assert ENV_INFO_PATH.exists(), f"Missing environment.json: {ENV_INFO_PATH}"
    with ENV_INFO_PATH.open("r", encoding="utf-8") as f:
        env = json.load(f)

    for key in ("os", "python", "cpu", "ram", "gpu", "libraries"):
        assert key in env

    assert env["gpu"]["cuda_available"] is True
    assert len(env["gpu"]["devices"]) >= 1
    assert "RTX 4050" in env["gpu"]["devices"][0]["name"]
    assert env["ram"]["total_gb"] > 0


def test_raw_runs_csv_completeness_and_validity() -> None:
    assert RAW_RUNS_PATH.exists(), f"Missing raw_runs.csv: {RAW_RUNS_PATH}"
    df = pd.read_csv(RAW_RUNS_PATH)

    assert df.shape == (100, 87), f"Unexpected raw_runs.csv shape: {df.shape}"
    assert int(df.isna().sum().sum()) == 0, "NaNs found in raw_runs.csv"

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    assert np.isfinite(df[numeric_cols].to_numpy()).all(), "Non-finite numeric values found"

    keys = set(zip(df["model"], df["subset_size"], df["seed"]))
    expected_keys = {(m, n, s) for m in MODEL_NAMES for n in SUBSET_SIZES for s in SEEDS}
    assert keys == expected_keys

    # Non-zero seed variance in every (model, subset_size) cell
    grouped = df.groupby(["model", "subset_size"])
    assert (grouped["test_accuracy"].std(ddof=1) > 0.0).all()
    assert (grouped["train_wall_time_s"].std(ddof=1) > 0.0).all()

    # Energy & VRAM validity
    assert (df["train_energy_validation_rel_diff_pct"] < 5.0).all()
    assert (df["infer_energy_validation_rel_diff_pct"] < 5.0).all()
    assert (df["train_codecarbon_energy_j"] > 0.0).all()
    assert (df["train_peak_vram_allocated_mb"] > 0.0).all()


def test_summary_tables_match_raw_runs() -> None:
    all_cond_path = SUMMARY_TABLES_DIR / "all_conditions_summary.csv"
    full_50k_path = SUMMARY_TABLES_DIR / "full_50k_summary.csv"
    assert all_cond_path.exists()
    assert full_50k_path.exists()

    raw = pd.read_csv(RAW_RUNS_PATH)
    all_cond = pd.read_csv(all_cond_path)
    full_50k = pd.read_csv(full_50k_path)

    assert len(all_cond) == 20
    assert len(full_50k) == 4

    for _, row in all_cond.iterrows():
        sub = raw[(raw["model"] == row["model"]) & (raw["subset_size"] == row["subset_size"])]
        assert len(sub) == 5
        assert np.isclose(row["test_accuracy_pct_mean"], sub["test_accuracy"].mean() * 100.0, atol=1e-9)
        assert np.isclose(
            row["test_accuracy_pct_std"], sub["test_accuracy"].std(ddof=1) * 100.0, atol=1e-9
        )
        assert np.isclose(row["train_wall_time_s_mean"], sub["train_wall_time_s"].mean(), atol=1e-9)
        assert np.isclose(
            row["train_energy_nvml_j_mean"], sub["train_energy_nvml_j"].mean(), atol=1e-9
        )

    for _, row in full_50k.iterrows():
        assert row["subset_size"] == 50000
        sub = raw[(raw["model"] == row["model"]) & (raw["subset_size"] == 50000)]
        assert np.isclose(row["infer_wall_time_s_mean"], sub["infer_wall_time_s"].mean(), atol=1e-9)
        assert np.isclose(row["infer_energy_nvml_j_mean"], sub["infer_energy_nvml_j"].mean(), atol=1e-9)


def test_ablation_csvs_when_present() -> None:
    amp_path = RESULTS_DIR / "ablation_amp.csv"
    if amp_path.exists():
        amp_df = pd.read_csv(amp_path)
        assert len(amp_df) == 10, f"Expected 10 AMP rows, got {len(amp_df)}"
        assert int(amp_df.isna().sum().sum()) == 0
        amp_num = amp_df.select_dtypes(include=[np.number]).columns
        assert np.isfinite(amp_df[amp_num].to_numpy()).all()
        assert set(zip(amp_df["model"], amp_df["seed"])) == {
            (m, s) for m in ("MediumCNN", "DeepCNN") for s in SEEDS
        }
        if "precision" in amp_df.columns:
            assert (amp_df["precision"] == "fp16_amp").all()

    cpu_gpu_path = RESULTS_DIR / "ablation_cpu_vs_gpu.csv"
    if cpu_gpu_path.exists():
        cg_df = pd.read_csv(cpu_gpu_path)
        assert len(cg_df) == 20, f"Expected 20 CPU-vs-GPU rows, got {len(cg_df)}"
        assert int(cg_df.isna().sum().sum()) == 0
        cg_num = cg_df.select_dtypes(include=[np.number]).columns
        assert np.isfinite(cg_df[cg_num].to_numpy()).all()
        assert set(zip(cg_df["model"], cg_df["seed"])) == {
            (m, s) for m in MODEL_NAMES for s in SEEDS
        }
        if "device" in cg_df.columns:
            assert (cg_df["device"] == "cpu").all()
