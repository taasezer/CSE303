"""Formal paired statistical significance tests (n=50,000, 5 seeds) and Green AI
ablation analysis (FP16 AMP & CPU vs. GPU inference) + Fig. 5 for CSE303.

Phase A reads results/raw_runs.csv and exports:
  - results/summary_tables/statistical_tests.{csv,md,tex}

Phase B reads results/ablation_amp.csv and results/ablation_cpu_vs_gpu.csv (along
with results/raw_runs.csv) and exports:
  - results/summary_tables/ablation_amp_summary.{csv,md,tex}
  - results/summary_tables/ablation_cpu_gpu_summary.{csv,md,tex}
  - paper/figures/fig5_green_ai_ablations.{png,pdf}
"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.analyze_results import (
    MODEL_ORDER,
    SECONDARY_COLORS,
    _df_to_latex_table,
    _df_to_markdown_table,
    _save_fig,
    configure_ieee_style,
)
from src.config import FIGURES_DIR, RAW_RUNS_PATH, RESULTS_DIR, SUMMARY_TABLES_DIR

ABLATION_AMP_PATH: Path = RESULTS_DIR / "ablation_amp.csv"
ABLATION_CPU_GPU_PATH: Path = RESULTS_DIR / "ablation_cpu_vs_gpu.csv"


def _holm_bonferroni(p_values: list[float]) -> list[float]:
    """Apply Holm-Bonferroni step-down adjustment to a family of p-values."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: (np.isnan(kv[1]), kv[1]))
    adjusted = [np.nan] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        if np.isnan(p_val):
            adjusted[orig_idx] = np.nan
            continue
        scaled = min(1.0, (m - rank) * float(p_val))
        running_max = max(running_max, scaled)
        adjusted[orig_idx] = running_max
    return adjusted


def _paired_comparison_stats(vals_a: np.ndarray, vals_b: np.ndarray) -> dict[str, float]:
    """Compute paired (vals_b - vals_a) mean diff, 95% t-CI, t-test, Wilcoxon, and Cohen's d_z."""
    diffs = np.asarray(vals_b, dtype=float) - np.asarray(vals_a, dtype=float)
    n = len(diffs)
    mean_a = float(np.mean(vals_a))
    mean_b = float(np.mean(vals_b))
    mean_diff = float(np.mean(diffs))
    std_diff = float(np.std(diffs, ddof=1)) if n > 1 else 0.0

    if n < 2 or std_diff == 0.0:
        # Degenerate zero-variance differences (e.g. deterministic VRAM delta)
        ci_low = mean_diff
        ci_high = mean_diff
        t_stat = np.inf * np.sign(mean_diff) if mean_diff != 0.0 else 0.0
        p_ttest = 0.0 if mean_diff != 0.0 else 1.0
        cohen_dz = np.inf * np.sign(mean_diff) if mean_diff != 0.0 else 0.0
    else:
        se = std_diff / np.sqrt(n)
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        ci_low = mean_diff - t_crit * se
        ci_high = mean_diff + t_crit * se
        t_res = stats.ttest_rel(vals_b, vals_a, alternative="two-sided")
        t_stat = float(t_res.statistic)
        p_ttest = float(t_res.pvalue)
        cohen_dz = mean_diff / std_diff

    if np.all(diffs == 0.0):
        w_stat = 0.0
        p_wilcoxon = 1.0
    else:
        w_res = stats.wilcoxon(vals_b, vals_a, zero_method="wilcox", alternative="two-sided", method="exact")
        w_stat = float(w_res.statistic)
        p_wilcoxon = float(w_res.pvalue)

    return {
        "n_seeds": float(n),
        "mean_a": mean_a,
        "mean_b": mean_b,
        "mean_diff_b_minus_a": mean_diff,
        "std_diff": std_diff,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "t_stat": t_stat,
        "p_ttest": p_ttest,
        "w_stat": w_stat,
        "p_wilcoxon": p_wilcoxon,
        "cohen_dz": cohen_dz,
    }


def compute_paired_statistical_tests(raw_csv: Path, tables_dir: Path) -> pd.DataFrame:
    """Compute paired 5-seed comparisons across all 6 model pairs at n=50,000."""
    df = pd.read_csv(raw_csv)
    max_n = int(df["subset_size"].max())
    sub = df[df["subset_size"] == max_n].copy()
    sub["test_accuracy_pct"] = sub["test_accuracy"] * 100.0
    sub["test_macro_f1_pct"] = sub["test_macro_f1"] * 100.0
    sub["infer_1x_wall_time_s"] = sub["infer_wall_time_s"]
    sub["infer_1x_energy_nvml_j"] = sub["infer_energy_nvml_j"]

    metrics = [
        ("test_accuracy_pct", "Test Accuracy (%)", 2),
        ("test_macro_f1_pct", "Macro F1 (%)", 2),
        ("train_wall_time_s", "Train Time (s)", 2),
        ("train_energy_nvml_j", "Train NVML Energy (J)", 1),
        ("infer_1x_wall_time_s", "Infer 1x Time (s)", 3),
        ("infer_1x_energy_nvml_j", "Infer 1x NVML Energy (J)", 2),
    ]

    available_models = [m for m in MODEL_ORDER if m in sub["model"].unique()]
    model_pairs = list(combinations(available_models, 2))
    rows: list[dict[str, Any]] = []

    for metric_col, metric_label, _dec in metrics:
        metric_rows: list[dict[str, Any]] = []
        for model_a, model_b in model_pairs:
            df_a = sub[sub["model"] == model_a].sort_values("seed")
            df_b = sub[sub["model"] == model_b].sort_values("seed")
            if not np.array_equal(df_a["seed"].to_numpy(), df_b["seed"].to_numpy()):
                raise ValueError(f"Seed mismatch between {model_a} and {model_b} at n={max_n}.")

            st = _paired_comparison_stats(
                df_a[metric_col].to_numpy(dtype=float),
                df_b[metric_col].to_numpy(dtype=float),
            )
            metric_rows.append(
                {
                    "subset_size": max_n,
                    "metric": metric_col,
                    "metric_label": metric_label,
                    "model_a": model_a,
                    "model_b": model_b,
                    "pair": f"{model_b} - {model_a}",
                    "n_seeds": int(st["n_seeds"]),
                    "mean_a": st["mean_a"],
                    "mean_b": st["mean_b"],
                    "mean_diff_b_minus_a": st["mean_diff_b_minus_a"],
                    "std_diff": st["std_diff"],
                    "ci95_low": st["ci95_low"],
                    "ci95_high": st["ci95_high"],
                    "t_stat": st["t_stat"],
                    "p_ttest": st["p_ttest"],
                    "p_holm_ttest": np.nan,  # filled below per metric (m=6)
                    "w_stat": st["w_stat"],
                    "p_wilcoxon": st["p_wilcoxon"],
                    "cohen_dz": st["cohen_dz"],
                }
            )

        holm_vals = _holm_bonferroni([r["p_ttest"] for r in metric_rows])
        for r, hp in zip(metric_rows, holm_vals):
            r["p_holm_ttest"] = hp
        rows.extend(metric_rows)

    res_df = pd.DataFrame(rows)
    tables_dir.mkdir(parents=True, exist_ok=True)
    csv_path = tables_dir / "statistical_tests.csv"
    res_df.to_csv(csv_path, index=False)

    # Formatted Markdown & LaTeX tables
    dec_map = {m_col: dec for m_col, _, dec in metrics}
    md_rows = []
    tex_rows = []
    for _, r in res_df.iterrows():
        dec = dec_map[r["metric"]]
        diff_str = f"{r['mean_diff_b_minus_a']:+.{dec}f}"
        ci_str = f"[{r['ci95_low']:+.{dec}f}, {r['ci95_high']:+.{dec}f}]"
        p_t_str = f"{r['p_ttest']:.4e}" if r["p_ttest"] < 1e-3 else f"{r['p_ttest']:.4f}"
        p_h_str = f"{r['p_holm_ttest']:.4e}" if r["p_holm_ttest"] < 1e-3 else f"{r['p_holm_ttest']:.4f}"
        md_rows.append(
            {
                "Metric": r["metric_label"],
                "Comparison (B - A)": r["pair"],
                "Mean Diff": diff_str,
                "95% t-CI": ci_str,
                "p (t-test)": p_t_str,
                "p_Holm": p_h_str,
                "p (Wilcoxon)": f"{r['p_wilcoxon']:.4f}",
                "Cohen's d_z": f"{r['cohen_dz']:+.2f}",
            }
        )
        tex_rows.append(
            {
                "Metric": r["metric_label"],
                "B - A": r["pair"],
                "Diff": f"${diff_str}$",
                "95% CI": f"${ci_str}$",
                "$p_{\\mathrm{t}}$": f"${p_t_str}$",
                "$p_{\\mathrm{Holm}}$": f"${p_h_str}$",
                "$p_{\\mathrm{Wilc}}$": f"${r['p_wilcoxon']:.4f}$",
                "$d_z$": f"${r['cohen_dz']:+.2f}$",
            }
        )

    md_text = (
        f"# Paired 5-Seed Statistical Significance Tests at n={max_n}\n\n"
        "> Note: Paired differences are computed as `(B - A)` across seeds `[42, 123, 456, 789, 2026]`. "
        "Holm-Bonferroni (`p_Holm`) adjusts across the 6 model pairs within each metric. "
        "For N=5 paired observations, the minimum achievable two-sided exact Wilcoxon signed-rank p-value is `0.0625`.\n\n"
        + _df_to_markdown_table(pd.DataFrame(md_rows))
    )
    (tables_dir / "statistical_tests.md").write_text(md_text, encoding="utf-8")

    tex_text = _df_to_latex_table(
        pd.DataFrame(tex_rows),
        caption=(
            f"Paired 5-Seed Statistical Significance Tests at $n = {max_n:,}$ "
            "(Two-Sided Paired $t$-Test, Holm--Bonferroni Adjustment Across 6 Pairs, Exact Wilcoxon Signed-Rank Test with Minimum $p = 0.0625$ for $N=5$, and Paired Cohen's $d_z$)"
        ),
        label="tab:statistical_tests",
        wide=True,
    )
    (tables_dir / "statistical_tests.tex").write_text(tex_text, encoding="utf-8")
    return res_df


def _pick_col(df: pd.DataFrame, candidates: list[str]) -> str:
    """Return the first column name from candidates present in df."""
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(f"None of columns {candidates} found in dataframe columns: {list(df.columns)}")


def compute_amp_ablation_summary(
    raw_csv: Path,
    amp_csv: Path,
    tables_dir: Path,
) -> pd.DataFrame:
    """Compare FP32 baseline (raw_runs.csv) vs FP16 AMP (ablation_amp.csv) at n=50,000."""
    raw_df = pd.read_csv(raw_csv)
    amp_df = pd.read_csv(amp_csv)
    max_n = int(amp_df["subset_size"].max()) if "subset_size" in amp_df.columns else int(raw_df["subset_size"].max())

    base_sub = raw_df[raw_df["subset_size"] == max_n].copy()
    amp_sub = amp_df[amp_df["subset_size"] == max_n].copy() if "subset_size" in amp_df.columns else amp_df.copy()

    for d in (base_sub, amp_sub):
        d["test_accuracy_pct"] = d["test_accuracy"] * 100.0
        d["test_macro_f1_pct"] = d["test_macro_f1"] * 100.0

    models = [m for m in MODEL_ORDER if m in amp_sub["model"].unique()]
    rows: list[dict[str, Any]] = []

    metric_specs = [
        ("test_accuracy_pct", "Test Accuracy (%)", "pp"),
        ("test_macro_f1_pct", "Macro F1 (%)", "pp"),
        ("train_wall_time_s", "Train Time (s)", "pct"),
        ("train_peak_vram_allocated_mb", "Train Peak VRAM (MB)", "pct"),
        ("train_energy_nvml_j", "Train NVML Energy (J)", "pct"),
        ("train_codecarbon_co2_g", "Train CodeCarbon CO2eq (g)", "pct"),
        ("infer_wall_time_s", "Infer 1x Time (s)", "pct"),
        ("infer_energy_nvml_j", "Infer 1x NVML Energy (J)", "pct"),
    ]

    for model in models:
        b = base_sub[base_sub["model"] == model].sort_values("seed")
        a = amp_sub[amp_sub["model"] == model].sort_values("seed")
        if not np.array_equal(b["seed"].to_numpy(), a["seed"].to_numpy()):
            raise ValueError(f"Seed mismatch in FP32 vs FP16 AMP for {model}.")

        for col, label, delta_kind in metric_specs:
            vb = b[col].to_numpy(dtype=float)
            va = a[col].to_numpy(dtype=float)
            st = _paired_comparison_stats(vb, va)
            mean_b = float(np.mean(vb))
            std_b = float(np.std(vb, ddof=1))
            mean_a = float(np.mean(va))
            std_a = float(np.std(va, ddof=1))
            rel_change_pct = ((mean_a - mean_b) / mean_b * 100.0) if mean_b != 0 else np.nan
            speedup_or_saving = (mean_b / mean_a) if mean_a != 0 else np.nan

            rows.append(
                {
                    "model": model,
                    "subset_size": max_n,
                    "metric": col,
                    "metric_label": label,
                    "delta_kind": delta_kind,
                    "n_seeds": int(len(vb)),
                    "fp32_mean": mean_b,
                    "fp32_std": std_b,
                    "fp16_amp_mean": mean_a,
                    "fp16_amp_std": std_a,
                    "paired_diff_amp_minus_fp32": st["mean_diff_b_minus_a"],
                    "paired_diff_std": st["std_diff"],
                    "rel_change_pct": float(rel_change_pct),
                    "fp32_over_fp16_ratio": float(speedup_or_saving),
                    "p_ttest": st["p_ttest"],
                    "p_wilcoxon": st["p_wilcoxon"],
                    "cohen_dz": st["cohen_dz"],
                }
            )

    res_df = pd.DataFrame(rows)
    tables_dir.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(tables_dir / "ablation_amp_summary.csv", index=False)

    md_rows = []
    tex_rows = []
    for _, r in res_df.iterrows():
        dec = 2 if "pct" in r["metric"] or "Accuracy" in r["metric_label"] or "F1" in r["metric_label"] or "Time" in r["metric_label"] else 1
        if "CO2eq" in r["metric_label"] or "Infer 1x Time" in r["metric_label"]:
            dec = 3 if "Time" in r["metric_label"] else 4
        elif "Infer 1x NVML" in r["metric_label"]:
            dec = 2
        fp32_s = f"{r['fp32_mean']:.{dec}f} ± {r['fp32_std']:.{dec}f}"
        amp_s = f"{r['fp16_amp_mean']:.{dec}f} ± {r['fp16_amp_std']:.{dec}f}"
        delta_s = (
            f"{r['paired_diff_amp_minus_fp32']:+.2f} pp"
            if r["delta_kind"] == "pp"
            else f"{r['rel_change_pct']:+.1f}% ({r['fp32_over_fp16_ratio']:.2f}x)"
        )
        p_str = f"{r['p_ttest']:.4e}" if r["p_ttest"] < 1e-3 else f"{r['p_ttest']:.4f}"
        dz_str = "const" if np.isinf(r["cohen_dz"]) else f"{r['cohen_dz']:+.2f}"

        md_rows.append(
            {
                "Model": r["model"],
                "Metric": r["metric_label"],
                "FP32 Baseline": fp32_s,
                "FP16 AMP": amp_s,
                "Delta (AMP vs FP32)": delta_s,
                "p (paired t)": p_str,
                "Cohen's d_z": dz_str,
            }
        )
        delta_tex = (
            f"${r['paired_diff_amp_minus_fp32']:+.2f}$ pp"
            if r["delta_kind"] == "pp"
            else f"${r['rel_change_pct']:+.1f}%$ (${r['fp32_over_fp16_ratio']:.2f}\\times$)"
        )
        tex_rows.append(
            {
                "Model": r["model"],
                "Metric": r["metric_label"],
                "FP32": f"${r['fp32_mean']:.{dec}f} \\pm {r['fp32_std']:.{dec}f}$",
                "FP16 AMP": f"${r['fp16_amp_mean']:.{dec}f} \\pm {r['fp16_amp_std']:.{dec}f}$",
                "Delta": delta_tex,
                "$p_{\\mathrm{t}}$": f"${p_str}$",
                "$d_z$": "const" if np.isinf(r["cohen_dz"]) else f"${r['cohen_dz']:+.2f}$",
            }
        )

    (tables_dir / "ablation_amp_summary.md").write_text(
        f"# FP32 vs. FP16 Mixed Precision (AMP) Ablation Summary at n={max_n} (5 seeds)\n\n"
        + _df_to_markdown_table(pd.DataFrame(md_rows)),
        encoding="utf-8",
    )
    (tables_dir / "ablation_amp_summary.tex").write_text(
        _df_to_latex_table(
            pd.DataFrame(tex_rows),
            caption=f"Paired FP32 vs.\\ FP16 Mixed Precision (AMP) Ablation Summary at $n = {max_n:,}$ (Mean $\\pm$ Std across 5 Seeds)",
            label="tab:ablation_amp",
            wide=True,
        ),
        encoding="utf-8",
    )
    return res_df


def compute_cpu_vs_gpu_summary(
    raw_csv: Path,
    cpu_csv: Path,
    tables_dir: Path,
) -> pd.DataFrame:
    """Compare CPU vs GPU 10,000-image inference time and CodeCarbon energy across all 4 models."""
    raw_df = pd.read_csv(raw_csv)
    cpu_df = pd.read_csv(cpu_csv)

    max_n = int(raw_df["subset_size"].max())
    gpu_sub = raw_df[raw_df["subset_size"] == max_n].copy()

    t_col = _pick_col(cpu_df, ["infer_1x_wall_time_s", "infer_wall_time_s"])
    ms_col = _pick_col(cpu_df, ["infer_ms_per_sample", "infer_latency_ms_per_sample"])
    e_col = _pick_col(cpu_df, ["infer_1x_codecarbon_energy_j", "infer_codecarbon_energy_j"])
    co2_col = _pick_col(cpu_df, ["infer_1x_codecarbon_co2_g", "infer_codecarbon_co2_g"])
    ram_col = _pick_col(cpu_df, ["infer_peak_ram_mb", "peak_ram_mb"])

    models = [m for m in MODEL_ORDER if m in cpu_df["model"].unique()]
    rows: list[dict[str, Any]] = []

    for model in models:
        g = gpu_sub[gpu_sub["model"] == model].sort_values("seed")
        c = cpu_df[cpu_df["model"] == model].sort_values("seed")
        if not np.array_equal(g["seed"].to_numpy(), c["seed"].to_numpy()):
            raise ValueError(f"Seed mismatch in CPU vs GPU inference for {model}.")

        g_t = g["infer_wall_time_s"].to_numpy(dtype=float)
        c_t = c[t_col].to_numpy(dtype=float)
        g_ms = g["infer_latency_ms_per_sample"].to_numpy(dtype=float)
        c_ms = c[ms_col].to_numpy(dtype=float)
        g_cc_j = g["infer_codecarbon_energy_j"].to_numpy(dtype=float)
        c_cc_j = c[e_col].to_numpy(dtype=float)
        g_co2 = g["infer_codecarbon_co2_g"].to_numpy(dtype=float)
        c_co2 = c[co2_col].to_numpy(dtype=float)
        c_ram = c[ram_col].to_numpy(dtype=float)

        rows.append(
            {
                "model": model,
                "n_seeds": int(len(g_t)),
                "cpu_infer_1x_s_mean": float(np.mean(c_t)),
                "cpu_infer_1x_s_std": float(np.std(c_t, ddof=1)),
                "gpu_infer_1x_s_mean": float(np.mean(g_t)),
                "gpu_infer_1x_s_std": float(np.std(g_t, ddof=1)),
                "gpu_speedup_x": float(np.mean(c_t) / np.mean(g_t)),
                "cpu_ms_per_sample_mean": float(np.mean(c_ms)),
                "cpu_ms_per_sample_std": float(np.std(c_ms, ddof=1)),
                "gpu_ms_per_sample_mean": float(np.mean(g_ms)),
                "gpu_ms_per_sample_std": float(np.std(g_ms, ddof=1)),
                "cpu_cc_energy_j_mean": float(np.mean(c_cc_j)),
                "cpu_cc_energy_j_std": float(np.std(c_cc_j, ddof=1)),
                "gpu_cc_energy_j_mean": float(np.mean(g_cc_j)),
                "gpu_cc_energy_j_std": float(np.std(g_cc_j, ddof=1)),
                "cpu_over_gpu_cc_energy_ratio": float(np.mean(c_cc_j) / np.mean(g_cc_j)),
                "cpu_co2_g_mean": float(np.mean(c_co2)),
                "cpu_co2_g_std": float(np.std(c_co2, ddof=1)),
                "gpu_co2_g_mean": float(np.mean(g_co2)),
                "gpu_co2_g_std": float(np.std(g_co2, ddof=1)),
                "cpu_peak_ram_mb_mean": float(np.mean(c_ram)),
                "cpu_peak_ram_mb_std": float(np.std(c_ram, ddof=1)),
            }
        )

    res_df = pd.DataFrame(rows)
    tables_dir.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(tables_dir / "ablation_cpu_gpu_summary.csv", index=False)

    md_rows = []
    tex_rows = []
    for _, r in res_df.iterrows():
        md_rows.append(
            {
                "Model": r["model"],
                "CPU 10k Time (s)": f"{r['cpu_infer_1x_s_mean']:.3f} ± {r['cpu_infer_1x_s_std']:.3f}",
                "GPU 10k Time (s)": f"{r['gpu_infer_1x_s_mean']:.3f} ± {r['gpu_infer_1x_s_std']:.3f}",
                "GPU Speedup": f"{r['gpu_speedup_x']:.2f}x",
                "CPU CC Energy (J)": f"{r['cpu_cc_energy_j_mean']:.2f} ± {r['cpu_cc_energy_j_std']:.2f}",
                "GPU CC Energy (J)": f"{r['gpu_cc_energy_j_mean']:.2f} ± {r['gpu_cc_energy_j_std']:.2f}",
                "CPU/GPU Energy Ratio": f"{r['cpu_over_gpu_cc_energy_ratio']:.2f}x",
                "CPU CO2eq (g)": f"{r['cpu_co2_g_mean']:.5f} ± {r['cpu_co2_g_std']:.5f}",
                "GPU CO2eq (g)": f"{r['gpu_co2_g_mean']:.5f} ± {r['gpu_co2_g_std']:.5f}",
            }
        )
        tex_rows.append(
            {
                "Model": r["model"],
                "CPU T (s)": f"${r['cpu_infer_1x_s_mean']:.3f} \\pm {r['cpu_infer_1x_s_std']:.3f}$",
                "GPU T (s)": f"${r['gpu_infer_1x_s_mean']:.3f} \\pm {r['gpu_infer_1x_s_std']:.3f}$",
                "Speedup": f"${r['gpu_speedup_x']:.2f}\\times$",
                "CPU E_CC (J)": f"${r['cpu_cc_energy_j_mean']:.2f} \\pm {r['cpu_cc_energy_j_std']:.2f}$",
                "GPU E_CC (J)": f"${r['gpu_cc_energy_j_mean']:.2f} \\pm {r['gpu_cc_energy_j_std']:.2f}$",
                "E Ratio": f"${r['cpu_over_gpu_cc_energy_ratio']:.2f}\\times$",
            }
        )

    (tables_dir / "ablation_cpu_gpu_summary.md").write_text(
        f"# CPU (i7-13650HX) vs. GPU (RTX 4050) 10,000-Image Inference Summary (5 seeds)\n\n"
        + _df_to_markdown_table(pd.DataFrame(md_rows)),
        encoding="utf-8",
    )
    (tables_dir / "ablation_cpu_gpu_summary.tex").write_text(
        _df_to_latex_table(
            pd.DataFrame(tex_rows),
            caption="CPU (Intel Core i7-13650HX) vs.\\ GPU (NVIDIA RTX 4050) 10{,}000-Image Inference Time and CodeCarbon Energy Comparison (Mean $\\pm$ Std across 5 Seeds)",
            label="tab:ablation_cpu_gpu",
            wide=True,
        ),
        encoding="utf-8",
    )
    return res_df


def plot_fig5_green_ai_ablations(
    amp_summary: pd.DataFrame,
    cpu_gpu_summary: pd.DataFrame,
    figures_dir: Path,
) -> tuple[Path, Path]:
    """Generate 2-panel IEEE Fig. 5: (a) FP32 vs FP16 AMP normalized bars & (b) CPU vs GPU inference."""
    configure_ieee_style()
    fig, (ax_amp, ax_cg) = plt.subplots(1, 2, figsize=(11.8, 4.5))

    # Panel (a): FP16 AMP relative to FP32 (= 100%) across Time, VRAM, NVML Energy, and Delta Acc (pp)
    amp_metrics = [
        ("train_wall_time_s", "Train Time"),
        ("train_peak_vram_allocated_mb", "Peak VRAM"),
        ("train_energy_nvml_j", "NVML Energy"),
        ("train_codecarbon_co2_g", "CO$_2$eq"),
    ]
    amp_models = [m for m in MODEL_ORDER if m in amp_summary["model"].unique()]
    x_a = np.arange(len(amp_metrics))
    # Grouped bars: 100% FP32 ref line + FP16 AMP bar per model
    bar_w = 0.34
    model_colors = {"MediumCNN": "#009E73", "DeepCNN": "#D55E00"}
    ax_amp.axhline(100.0, color="#333333", linestyle="--", linewidth=1.2, label="FP32 Baseline (100%)")

    max_amp_top = 105.0
    for idx, model in enumerate(amp_models):
        offset = (idx - (len(amp_models) - 1) / 2) * bar_w
        pct_vals = []
        pct_stds = []
        rel_changes = []
        for m_col, _ in amp_metrics:
            row = amp_summary[(amp_summary["model"] == model) & (amp_summary["metric"] == m_col)].iloc[0]
            base_m = float(row["fp32_mean"])
            amp_m = float(row["fp16_amp_mean"])
            amp_s = float(row["fp16_amp_std"])
            pct_vals.append(amp_m / base_m * 100.0)
            pct_stds.append(amp_s / base_m * 100.0)
            rel_changes.append(float(row["rel_change_pct"]))

        max_amp_top = max(max_amp_top, max(v + s for v, s in zip(pct_vals, pct_stds)))
        acc_row = amp_summary[(amp_summary["model"] == model) & (amp_summary["metric"] == "test_accuracy_pct")].iloc[0]
        acc_delta = float(acc_row["paired_diff_amp_minus_fp32"])
        bars = ax_amp.bar(
            x_a + offset,
            pct_vals,
            bar_w,
            yerr=pct_stds,
            capsize=3,
            color=model_colors.get(model, "#0072B2"),
            edgecolor="#222222",
            linewidth=0.6,
            label=f"{model} AMP ($\\Delta$Acc {acc_delta:+.2f} pp)",
        )
        for bar, err, rc in zip(bars, pct_stds, rel_changes):
            val = bar.get_height()
            ax_amp.text(
                bar.get_x() + bar.get_width() / 2,
                val + err + 2.5,
                f"{rc:+.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
            )

    ax_amp.set_title("(a) FP16 AMP vs. FP32 Baseline ($n=50{,}000$)")
    ax_amp.set_ylabel("FP16 AMP Cost (% of FP32 Baseline)")
    ax_amp.set_xticks(x_a)
    ax_amp.set_xticklabels([lbl for _, lbl in amp_metrics])
    ax_amp.set_ylim(0, max_amp_top * 1.24)
    ax_amp.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=7.6)

    # Panel (b): CPU vs GPU 10k-image Inference Time (solid) & CodeCarbon Energy (hatched) on log scale
    cg_models = [m for m in MODEL_ORDER if m in cpu_gpu_summary["model"].unique()]
    cg = cpu_gpu_summary.set_index("model").loc[cg_models]
    x_b = np.arange(len(cg_models))
    w_b = 0.20

    cpu_t = cg["cpu_infer_1x_s_mean"].to_numpy(dtype=float)
    cpu_t_s = cg["cpu_infer_1x_s_std"].to_numpy(dtype=float)
    gpu_t = cg["gpu_infer_1x_s_mean"].to_numpy(dtype=float)
    gpu_t_s = cg["gpu_infer_1x_s_std"].to_numpy(dtype=float)
    cpu_e = cg["cpu_cc_energy_j_mean"].to_numpy(dtype=float)
    cpu_e_s = cg["cpu_cc_energy_j_std"].to_numpy(dtype=float)
    gpu_e = cg["gpu_cc_energy_j_mean"].to_numpy(dtype=float)
    gpu_e_s = cg["gpu_cc_energy_j_std"].to_numpy(dtype=float)
    speedups = cg["gpu_speedup_x"].to_numpy(dtype=float)
    e_ratios = cg["cpu_over_gpu_cc_energy_ratio"].to_numpy(dtype=float)

    b_ct = ax_cg.bar(
        x_b - 1.5 * w_b, cpu_t, w_b, yerr=cpu_t_s, capsize=2.5,
        color="#E69F00", edgecolor="#222222", linewidth=0.6, label="CPU Time (s)",
    )
    b_gt = ax_cg.bar(
        x_b - 0.5 * w_b, gpu_t, w_b, yerr=gpu_t_s, capsize=2.5,
        color="#0072B2", edgecolor="#222222", linewidth=0.6, label="GPU Time (s)",
    )
    b_ce = ax_cg.bar(
        x_b + 0.5 * w_b, cpu_e, w_b, yerr=cpu_e_s, capsize=2.5,
        color="#F0E442", edgecolor="#222222", linewidth=0.6, hatch="//", label="CPU CC Energy (J)",
    )
    b_ge = ax_cg.bar(
        x_b + 1.5 * w_b, gpu_e, w_b, yerr=gpu_e_s, capsize=2.5,
        color="#56B4E9", edgecolor="#222222", linewidth=0.6, hatch="//", label="GPU CC Energy (J)",
    )

    ax_cg.set_yscale("log")
    ymax_b = max(np.max(cpu_t + cpu_t_s), np.max(cpu_e + cpu_e_s)) * 5.0
    ymin_b = max(min(np.min(gpu_t), np.min(gpu_e)) * 0.4, 1e-2)
    ax_cg.set_ylim(ymin_b, ymax_b)

    for i in range(len(cg_models)):
        top_t = max(cpu_t[i] + cpu_t_s[i], gpu_t[i] + gpu_t_s[i])
        top_e = max(cpu_e[i] + cpu_e_s[i], gpu_e[i] + gpu_e_s[i])
        ax_cg.text(
            x_b[i] - 1.0 * w_b,
            top_t * 1.25,
            f"{speedups[i]:.1f}×\nfaster",
            ha="center",
            va="bottom",
            fontsize=7.0,
            color="#005588",
            fontweight="bold",
        )
        ax_cg.text(
            x_b[i] + 1.0 * w_b,
            top_e * 1.25,
            f"{e_ratios[i]:.1f}×\nenergy",
            ha="center",
            va="bottom",
            fontsize=7.0,
            color="#884400",
            fontweight="bold",
        )

    ax_cg.set_title("(b) CPU vs. GPU 10k Inference Time & Energy")
    ax_cg.set_ylabel("Time (s) / CodeCarbon Energy (J), log scale")
    ax_cg.set_xticks(x_b)
    ax_cg.set_xticklabels(cg_models)
    ax_cg.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.93, fontsize=7.6)

    fig.tight_layout()
    return _save_fig(fig, figures_dir, "fig5_green_ai_ablations")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run paired statistical tests and Green AI ablation analysis.")
    parser.add_argument("--raw-csv", type=Path, default=RAW_RUNS_PATH)
    parser.add_argument("--amp-csv", type=Path, default=ABLATION_AMP_PATH)
    parser.add_argument("--cpu-csv", type=Path, default=ABLATION_CPU_GPU_PATH)
    parser.add_argument("--tables-dir", type=Path, default=SUMMARY_TABLES_DIR)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    parser.add_argument("--phase-a-only", action="store_true", help="Run only Phase A paired statistical tests.")
    args = parser.parse_args()

    stat_df = compute_paired_statistical_tests(args.raw_csv, args.tables_dir)
    print(f"Phase A complete: {len(stat_df)} pairwise comparisons exported to {args.tables_dir / 'statistical_tests.csv'}")

    if args.phase_a_only:
        return

    if args.amp_csv.exists() and args.cpu_csv.exists():
        amp_df = compute_amp_ablation_summary(args.raw_csv, args.amp_csv, args.tables_dir)
        cg_df = compute_cpu_vs_gpu_summary(args.raw_csv, args.cpu_csv, args.tables_dir)
        fig5_png, fig5_pdf = plot_fig5_green_ai_ablations(amp_df, cg_df, args.figures_dir)
        print(f"Phase B complete: AMP ({len(amp_df)} rows), CPU vs GPU ({len(cg_df)} rows), Fig 5 -> {fig5_png}, {fig5_pdf}")
    else:
        print("Phase B skipped: ablation_amp.csv / ablation_cpu_vs_gpu.csv not both present yet.")


if __name__ == "__main__":
    main()
