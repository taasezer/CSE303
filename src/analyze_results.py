"""Statistical analysis, complexity scaling fits, summary table exports, and
publication-grade IEEE figures for CSE303 Deep Learning benchmarks.

Reads experimental runs from results/raw_runs.csv and representative NVML power
traces from results/power_traces/, computes exact mean +/- std (ddof=1) across
seeds, fits linear and power-law scaling relationships, validates E_NVML against
P_avg * T, exports CSV/Markdown/LaTeX summary tables to results/summary_tables/,
and renders 4 publication-grade 300 DPI PNG + PDF figures to paper/figures/.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.config import (
    FIGURES_DIR,
    POWER_TRACES_DIR,
    RAW_RUNS_PATH,
    SUBSET_SIZES,
    SUMMARY_TABLES_DIR,
)

MODEL_ORDER: list[str] = ["MLP", "SmallCNN", "MediumCNN", "DeepCNN"]

# Okabe-Ito colorblind-safe palette & distinct markers/linestyles
MODEL_STYLES: dict[str, dict[str, Any]] = {
    "MLP": {"color": "#0072B2", "marker": "o", "linestyle": "-", "label": "MLP"},
    "SmallCNN": {"color": "#E69F00", "marker": "s", "linestyle": "--", "label": "SmallCNN"},
    "MediumCNN": {"color": "#009E73", "marker": "^", "linestyle": "-.", "label": "MediumCNN"},
    "DeepCNN": {"color": "#D55E00", "marker": "D", "linestyle": ":", "label": "DeepCNN"},
}

SECONDARY_COLORS: dict[str, str] = {
    "nvml": "#0072B2",
    "codecarbon": "#CC79A7",
    "cc_gpu": "#0072B2",
    "cc_cpu": "#E69F00",
    "cc_ram": "#56B4E9",
    "train": "#0072B2",
    "infer": "#D55E00",
    "identity": "#333333",
}


def configure_ieee_style() -> None:
    """Configure clean matplotlib defaults suited for two-column IEEE figures."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "figure.titlesize": 11.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def add_derived_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Add unit conversions and per-run efficiency ratios prior to aggregation."""
    out = df.copy()

    # Percentage representations for classification metrics
    for col, pct_col in [
        ("test_accuracy", "test_accuracy_pct"),
        ("test_macro_precision", "test_macro_precision_pct"),
        ("test_macro_recall", "test_macro_recall_pct"),
        ("test_macro_f1", "test_macro_f1_pct"),
    ]:
        if col in out.columns:
            out[pct_col] = out[col] * 100.0

    # Complexity ratios
    out["flops_m"] = out["total_flops"] / 1e6
    out["macs_m"] = out["total_macs"] / 1e6
    out["flops_per_param"] = out["total_flops"] / out["parameters"]

    # CodeCarbon component energy in Joules (1 kWh = 3.6e6 J)
    for prefix in ("train_codecarbon", "infer_total_codecarbon"):
        for comp in ("cpu", "gpu", "ram"):
            kwh_col = f"{prefix}_{comp}_energy_kwh"
            j_col = f"{prefix}_{comp}_energy_j"
            if kwh_col in out.columns:
                out[j_col] = out[kwh_col] * 3.6e6

    # Single-pass inference CodeCarbon component breakdown
    if "infer_repeats" in out.columns:
        repeats = out["infer_repeats"].replace(0, np.nan)
        for comp in ("cpu", "gpu", "ram"):
            tot_j = f"infer_total_codecarbon_{comp}_energy_j"
            if tot_j in out.columns:
                out[f"infer_codecarbon_{comp}_energy_j"] = out[tot_j] / repeats

    # Per-run efficiency ratios (computed per seed so std reflects real seed variance)
    train_e_j = out["train_energy_nvml_j"].replace(0, np.nan)
    train_e_wh = out["train_energy_nvml_wh"].replace(0, np.nan)
    train_cc_j = out["train_codecarbon_energy_j"].replace(0, np.nan)
    train_t_s = out["train_wall_time_s"].replace(0, np.nan)
    infer_e_j = out["infer_energy_nvml_j"].replace(0, np.nan)

    out["acc_pct_per_train_j"] = out["test_accuracy_pct"] / train_e_j
    out["acc_per_train_j"] = out["test_accuracy"] / train_e_j
    out["f1_pct_per_train_wh"] = out["test_macro_f1_pct"] / train_e_wh
    out["f1_per_train_wh"] = out["test_macro_f1"] / train_e_wh
    out["f1_pct_per_train_j"] = out["test_macro_f1_pct"] / train_e_j
    out["acc_pct_per_train_cc_j"] = out["test_accuracy_pct"] / train_cc_j
    out["acc_pct_per_train_s"] = out["test_accuracy_pct"] / train_t_s
    out["train_samples_per_j"] = (out["subset_size"] * out["epochs"]) / train_e_j
    out["infer_samples_per_j"] = out["infer_test_samples_per_pass"] / infer_e_j

    return out


def aggregate_by_model_and_size(df: pd.DataFrame) -> pd.DataFrame:
    """Compute exact mean and sample std (ddof=1) across seeds per (model, subset_size)."""
    numeric_cols = [
        c
        for c in df.select_dtypes(include=[np.number]).columns
        if c not in {"subset_size", "seed", "epochs", "batch_size", "lr", "infer_repeats"}
    ]

    grouped = df.groupby(["model", "subset_size"], sort=False)
    rows: list[dict[str, Any]] = []
    available_models = [m for m in MODEL_ORDER if m in df["model"].unique()]
    available_sizes = sorted(df["subset_size"].unique())

    for model in available_models:
        for size in available_sizes:
            if (model, size) not in grouped.groups:
                continue
            sub = grouped.get_group((model, size))
            row: dict[str, Any] = {
                "model": model,
                "subset_size": int(size),
                "n_seeds": int(len(sub)),
            }
            for col in numeric_cols:
                vals = sub[col].dropna()
                row[f"{col}_mean"] = float(vals.mean()) if len(vals) > 0 else np.nan
                row[f"{col}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            rows.append(row)

    return pd.DataFrame(rows)


def fmt_pm(mean_val: float, std_val: float, decimals: int = 2, scientific: bool = False) -> str:
    """Format mean +/- std cleanly for Markdown and LaTeX tables."""
    if pd.isna(mean_val):
        return "N/A"
    if scientific:
        return f"{mean_val:.{decimals}e} ± {std_val:.{decimals}e}"
    return f"{mean_val:.{decimals}f} ± {std_val:.{decimals}f}"


def fmt_pm_tex(mean_val: float, std_val: float, decimals: int = 2) -> str:
    """Format mean \\pm std in LaTeX math delimiters."""
    if pd.isna(mean_val):
        return "N/A"
    return f"${mean_val:.{decimals}f} \\pm {std_val:.{decimals}f}$"


def _df_to_markdown_table(df: pd.DataFrame) -> str:
    """Render a DataFrame as a GitHub-Flavored Markdown table."""
    headers = list(df.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        cells = [str(row[h]) for h in headers]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _latex_escape(text: str) -> str:
    """Escape underscores and percent signs for safe LaTeX table text."""
    return (
        text.replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
    )


def _format_latex_cell(val: str) -> str:
    """Escape LaTeX special characters unless the cell is pure math ($...$)."""
    if val.startswith("$") and val.endswith("$"):
        return val
    return _latex_escape(val)


def _df_to_latex_table(
    df: pd.DataFrame,
    caption: str,
    label: str,
    col_spec: str | None = None,
    wide: bool = True,
) -> str:
    """Render a DataFrame as an IEEEtran-compatible LaTeX table snippet."""
    env = "table*" if wide else "table"
    if col_spec is None:
        col_spec = "l" + "r" * (len(df.columns) - 1)
    headers = " & ".join(
        str(c) if (str(c).startswith("$") and str(c).endswith("$")) else f"\\textbf{{{_latex_escape(str(c))}}}"
        for c in df.columns
    )
    body_lines: list[str] = []
    for _, row in df.iterrows():
        vals = [_format_latex_cell(str(row[c])) for c in df.columns]
        body_lines.append(" & ".join(vals) + " \\\\")

    return (
        f"\\begin{{{env}}}[t]\n"
        f"\\centering\n"
        f"\\caption{{{caption}}}\n"
        f"\\label{{{label}}}\n"
        f"\\begin{{tabular}}{{{col_spec}}}\n"
        f"\\hline\n"
        f"{headers} \\\\\n"
        f"\\hline\n"
        + "\n".join(body_lines)
        + "\n\\hline\n"
        f"\\end{{{env}}}\n"
    )


def compute_scaling_fits(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit linear and power-law models vs dataset size n, and vs FLOPs/Params."""
    targets = [
        ("train_wall_time_s", "Train Time (s)"),
        ("train_energy_nvml_j", "Train NVML Energy (J)"),
        ("train_codecarbon_energy_j", "Train CodeCarbon Energy (J)"),
        ("train_peak_vram_allocated_mb", "Train Peak VRAM Alloc (MB)"),
        ("train_peak_ram_mb", "Train Peak RAM (MB)"),
        ("test_accuracy_pct", "Test Accuracy (%)"),
    ]

    fit_rows: list[dict[str, Any]] = []
    available_models = [m for m in MODEL_ORDER if m in df["model"].unique()]
    for model in available_models:
        sub = df[df["model"] == model].sort_values("subset_size")
        x = sub["subset_size"].to_numpy(dtype=float)
        if len(np.unique(x)) < 2:
            continue

        for col, label in targets:
            y = sub[col].to_numpy(dtype=float)
            valid = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
            xv, yv = x[valid], y[valid]
            if len(xv) < 2:
                continue

            # Linear fit: y = a * n + b
            if np.ptp(yv) == 0.0:
                fit_rows.append(
                    {
                        "model": model,
                        "metric": col,
                        "metric_label": label,
                        "n_points": int(len(xv)),
                        "linear_slope": 0.0,
                        "linear_intercept": float(yv[0]),
                        "linear_r2": np.nan,
                        "power_coef_c": float(yv[0]),
                        "power_exponent_alpha": 0.0,
                        "power_r2_log": np.nan,
                        "power_r2_linear": np.nan,
                        "pearson_r": np.nan,
                        "pearson_p": np.nan,
                        "spearman_rho": np.nan,
                        "spearman_p": np.nan,
                    }
                )
                continue

            lin_res = stats.linregress(xv, yv)
            y_pred_lin = lin_res.slope * xv + lin_res.intercept
            ss_res_lin = float(np.sum((yv - y_pred_lin) ** 2))
            ss_tot = float(np.sum((yv - np.mean(yv)) ** 2))
            r2_lin = 1.0 - ss_res_lin / ss_tot if ss_tot > 0 else np.nan

            # Power-law fit: y = c * n^alpha via OLS on log-log
            lx, ly = np.log(xv), np.log(yv)
            pow_res = stats.linregress(lx, ly)
            alpha = float(pow_res.slope)
            coef_c = float(np.exp(pow_res.intercept))
            y_pred_pow = coef_c * (xv**alpha)
            ss_res_pow = float(np.sum((yv - y_pred_pow) ** 2))
            r2_pow_linear = 1.0 - ss_res_pow / ss_tot if ss_tot > 0 else np.nan
            r2_pow_log = float(pow_res.rvalue**2)

            pearson_r, pearson_p = stats.pearsonr(xv, yv)
            spearman_rho, spearman_p = stats.spearmanr(xv, yv)

            fit_rows.append(
                {
                    "model": model,
                    "metric": col,
                    "metric_label": label,
                    "n_points": int(len(xv)),
                    "linear_slope": float(lin_res.slope),
                    "linear_intercept": float(lin_res.intercept),
                    "linear_r2": float(r2_lin),
                    "power_coef_c": coef_c,
                    "power_exponent_alpha": alpha,
                    "power_r2_log": r2_pow_log,
                    "power_r2_linear": float(r2_pow_linear),
                    "pearson_r": float(pearson_r),
                    "pearson_p": float(pearson_p),
                    "spearman_rho": float(spearman_rho),
                    "spearman_p": float(spearman_p),
                }
            )

    # Cross-model complexity correlations at largest available n
    max_n = int(df["subset_size"].max())
    sub_max = df[df["subset_size"] == max_n]
    cross_rows: list[dict[str, Any]] = []
    if sub_max["model"].nunique() >= 3:
        x_predictors = [
            ("total_flops", "Total FLOPs"),
            ("parameters", "Parameter Count"),
        ]
        y_responses = [
            ("train_wall_time_s", "Train Time (s)"),
            ("train_energy_nvml_j", "Train NVML Energy (J)"),
            ("train_codecarbon_energy_j", "Train CodeCarbon Energy (J)"),
            ("infer_latency_ms_per_sample", "Infer Latency (ms/sample)"),
            ("infer_energy_nvml_j", "Infer NVML Energy (J/10k)"),
            ("train_peak_vram_allocated_mb", "Train Peak VRAM Alloc (MB)"),
        ]
        # Fit on model means at max_n (4 points) AND across individual runs (20 points)
        means_max = sub_max.groupby("model", as_index=False).mean(numeric_only=True)
        for pred_col, pred_label in x_predictors:
            for resp_col, resp_label in y_responses:
                xm = means_max[pred_col].to_numpy(dtype=float)
                ym = means_max[resp_col].to_numpy(dtype=float)
                lin_m = stats.linregress(xm, ym)
                pr_m, pp_m = stats.pearsonr(xm, ym)
                sr_m, sp_m = stats.spearmanr(xm, ym)

                xr = sub_max[pred_col].to_numpy(dtype=float)
                yr = sub_max[resp_col].to_numpy(dtype=float)
                pr_r, pp_r = stats.pearsonr(xr, yr)
                sr_r, sp_r = stats.spearmanr(xr, yr)

                cross_rows.append(
                    {
                        "subset_size": max_n,
                        "predictor": pred_col,
                        "predictor_label": pred_label,
                        "response": resp_col,
                        "response_label": resp_label,
                        "mean_linear_slope": float(lin_m.slope),
                        "mean_linear_intercept": float(lin_m.intercept),
                        "mean_r2": float(lin_m.rvalue**2),
                        "mean_pearson_r": float(pr_m),
                        "mean_pearson_p": float(pp_m),
                        "mean_spearman_rho": float(sr_m),
                        "mean_spearman_p": float(sp_m),
                        "all_runs_pearson_r": float(pr_r),
                        "all_runs_pearson_p": float(pp_r),
                        "all_runs_spearman_rho": float(sr_r),
                        "all_runs_spearman_p": float(sp_r),
                    }
                )

    return pd.DataFrame(fit_rows), pd.DataFrame(cross_rows)


def compute_nvml_validation(df: pd.DataFrame) -> pd.DataFrame:
    """Validate empirical NVML trapezoidal energy against P_avg * T across phases."""
    rows: list[dict[str, Any]] = []
    phases = [
        (
            "train",
            "train_energy_nvml_j",
            "train_p_avg_times_t_j",
            "train_energy_validation_rel_diff_pct",
            "train_codecarbon_energy_j",
        ),
        (
            "infer_10x",
            "infer_total_energy_nvml_j",
            "infer_total_p_avg_times_t_j",
            "infer_energy_validation_rel_diff_pct",
            "infer_total_codecarbon_energy_j",
        ),
    ]
    for phase_name, nvml_col, pt_col, diff_col, cc_col in phases:
        e_nvml = df[nvml_col].to_numpy(dtype=float)
        e_pt = df[pt_col].to_numpy(dtype=float)
        rel_diff = df[diff_col].to_numpy(dtype=float)
        e_cc = df[cc_col].to_numpy(dtype=float)
        lin = stats.linregress(e_pt, e_nvml)
        pr_pt, _ = stats.pearsonr(e_pt, e_nvml)
        pr_cc, _ = stats.pearsonr(e_nvml, e_cc)
        rows.append(
            {
                "phase": phase_name,
                "n_runs": int(len(df)),
                "mean_rel_diff_pct": float(np.mean(rel_diff)),
                "median_rel_diff_pct": float(np.median(rel_diff)),
                "max_rel_diff_pct": float(np.max(rel_diff)),
                "nvml_vs_pt_slope": float(lin.slope),
                "nvml_vs_pt_intercept_j": float(lin.intercept),
                "nvml_vs_pt_r2": float(lin.rvalue**2),
                "nvml_vs_pt_pearson_r": float(pr_pt),
                "cc_over_nvml_mean_ratio": float(np.mean(e_cc / e_nvml)),
                "cc_over_nvml_std_ratio": float(np.std(e_cc / e_nvml, ddof=1)) if len(df) > 1 else 0.0,
                "nvml_vs_cc_pearson_r": float(pr_cc),
            }
        )
    return pd.DataFrame(rows)


def export_summary_tables(
    agg_df: pd.DataFrame,
    fit_df: pd.DataFrame,
    cross_df: pd.DataFrame,
    val_df: pd.DataFrame,
    tables_dir: Path,
) -> dict[str, Path]:
    """Export all CSV, Markdown, and LaTeX summary tables."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    exported: dict[str, Path] = {}

    # 0. Master aggregated table across all (model, subset_size)
    all_csv = tables_dir / "all_conditions_summary.csv"
    agg_df.to_csv(all_csv, index=False)
    exported["all_conditions_csv"] = all_csv

    # 1. Full summary at largest subset size (n=50000 in full benchmark)
    max_n = int(agg_df["subset_size"].max())
    df_max = agg_df[agg_df["subset_size"] == max_n].copy()

    full_cols = [
        "model",
        "subset_size",
        "n_seeds",
        "parameters_mean",
        "model_size_mb_mean",
        "total_macs_mean",
        "total_flops_mean",
        "test_accuracy_pct_mean",
        "test_accuracy_pct_std",
        "test_macro_precision_pct_mean",
        "test_macro_precision_pct_std",
        "test_macro_recall_pct_mean",
        "test_macro_recall_pct_std",
        "test_macro_f1_pct_mean",
        "test_macro_f1_pct_std",
        "test_macro_roc_auc_mean",
        "test_macro_roc_auc_std",
        "train_wall_time_s_mean",
        "train_wall_time_s_std",
        "infer_wall_time_s_mean",
        "infer_wall_time_s_std",
        "infer_latency_ms_per_sample_mean",
        "infer_latency_ms_per_sample_std",
        "train_peak_ram_mb_mean",
        "train_peak_ram_mb_std",
        "train_peak_vram_allocated_mb_mean",
        "train_peak_vram_allocated_mb_std",
        "train_peak_vram_reserved_mb_mean",
        "train_peak_vram_reserved_mb_std",
        "infer_peak_vram_allocated_mb_mean",
        "infer_peak_vram_allocated_mb_std",
        "train_mean_power_w_mean",
        "train_mean_power_w_std",
        "train_energy_nvml_j_mean",
        "train_energy_nvml_j_std",
        "train_energy_nvml_wh_mean",
        "train_energy_nvml_wh_std",
        "infer_energy_nvml_j_mean",
        "infer_energy_nvml_j_std",
        "infer_energy_nvml_wh_mean",
        "infer_energy_nvml_wh_std",
        "infer_mean_power_w_mean",
        "infer_mean_power_w_std",
        "train_codecarbon_energy_j_mean",
        "train_codecarbon_energy_j_std",
        "train_codecarbon_energy_wh_mean",
        "train_codecarbon_energy_wh_std",
        "train_codecarbon_co2_g_mean",
        "train_codecarbon_co2_g_std",
        "infer_codecarbon_energy_j_mean",
        "infer_codecarbon_energy_j_std",
        "infer_codecarbon_energy_wh_mean",
        "infer_codecarbon_energy_wh_std",
        "infer_codecarbon_co2_g_mean",
        "infer_codecarbon_co2_g_std",
    ]
    full_csv_df = df_max[[c for c in full_cols if c in df_max.columns]]
    full_csv = tables_dir / "full_50k_summary.csv"
    full_csv_df.to_csv(full_csv, index=False)
    exported["full_50k_csv"] = full_csv

    # Formatted full_50k Markdown & LaTeX
    md_rows_full = []
    tex_rows_full = []
    for _, r in df_max.iterrows():
        md_rows_full.append(
            {
                "Model": r["model"],
                "Acc (%)": fmt_pm(r["test_accuracy_pct_mean"], r["test_accuracy_pct_std"], 2),
                "Macro Prec (%)": fmt_pm(r["test_macro_precision_pct_mean"], r["test_macro_precision_pct_std"], 2),
                "Macro Rec (%)": fmt_pm(r["test_macro_recall_pct_mean"], r["test_macro_recall_pct_std"], 2),
                "Macro F1 (%)": fmt_pm(r["test_macro_f1_pct_mean"], r["test_macro_f1_pct_std"], 2),
                "ROC-AUC": fmt_pm(r["test_macro_roc_auc_mean"], r["test_macro_roc_auc_std"], 4),
                "Train Time (s)": fmt_pm(r["train_wall_time_s_mean"], r["train_wall_time_s_std"], 2),
                "Infer 10k (s)": fmt_pm(r["infer_wall_time_s_mean"], r["infer_wall_time_s_std"], 3),
                "Lat (ms/img)": fmt_pm(r["infer_latency_ms_per_sample_mean"], r["infer_latency_ms_per_sample_std"], 4),
                "Train RAM (MB)": fmt_pm(r["train_peak_ram_mb_mean"], r["train_peak_ram_mb_std"], 1),
                "Train VRAM Alloc/Res (MB)": f"{fmt_pm(r['train_peak_vram_allocated_mb_mean'], r['train_peak_vram_allocated_mb_std'], 1)} / {r['train_peak_vram_reserved_mb_mean']:.0f}",
                "Train Power (W)": fmt_pm(r["train_mean_power_w_mean"], r["train_mean_power_w_std"], 2),
                "Train NVML (J)": fmt_pm(r["train_energy_nvml_j_mean"], r["train_energy_nvml_j_std"], 1),
                "Train NVML (Wh)": fmt_pm(r["train_energy_nvml_wh_mean"], r["train_energy_nvml_wh_std"], 4),
                "Infer NVML (J)": fmt_pm(r["infer_energy_nvml_j_mean"], r["infer_energy_nvml_j_std"], 2),
                "Train CC (J)": fmt_pm(r["train_codecarbon_energy_j_mean"], r["train_codecarbon_energy_j_std"], 1),
                "Train CO2eq (g)": fmt_pm(r["train_codecarbon_co2_g_mean"], r["train_codecarbon_co2_g_std"], 4),
                "Infer CC (J)": fmt_pm(r["infer_codecarbon_energy_j_mean"], r["infer_codecarbon_energy_j_std"], 2),
                "Infer CO2eq (g)": fmt_pm(r["infer_codecarbon_co2_g_mean"], r["infer_codecarbon_co2_g_std"], 5),
            }
        )
        tex_rows_full.append(
            {
                "Model": r["model"],
                "Acc (%)": fmt_pm_tex(r["test_accuracy_pct_mean"], r["test_accuracy_pct_std"], 2),
                "Macro F1 (%)": fmt_pm_tex(r["test_macro_f1_pct_mean"], r["test_macro_f1_pct_std"], 2),
                "ROC-AUC": fmt_pm_tex(r["test_macro_roc_auc_mean"], r["test_macro_roc_auc_std"], 4),
                "Train T (s)": fmt_pm_tex(r["train_wall_time_s_mean"], r["train_wall_time_s_std"], 2),
                "Infer 10k (s)": fmt_pm_tex(r["infer_wall_time_s_mean"], r["infer_wall_time_s_std"], 3),
                "VRAM (MB)": fmt_pm_tex(r["train_peak_vram_allocated_mb_mean"], r["train_peak_vram_allocated_mb_std"], 1),
                "RAM (MB)": fmt_pm_tex(r["train_peak_ram_mb_mean"], r["train_peak_ram_mb_std"], 1),
                "Train E_NVML (J)": fmt_pm_tex(r["train_energy_nvml_j_mean"], r["train_energy_nvml_j_std"], 1),
                "Infer E_NVML (J)": fmt_pm_tex(r["infer_energy_nvml_j_mean"], r["infer_energy_nvml_j_std"], 2),
                "Train CO2 (g)": fmt_pm_tex(r["train_codecarbon_co2_g_mean"], r["train_codecarbon_co2_g_std"], 4),
            }
        )

    full_md = tables_dir / "full_50k_summary.md"
    full_md.write_text(
        f"# Full Benchmark Summary at n={max_n} (mean ± std across {int(df_max['n_seeds'].iloc[0])} seeds)\n\n"
        + _df_to_markdown_table(pd.DataFrame(md_rows_full)),
        encoding="utf-8",
    )
    exported["full_50k_md"] = full_md

    full_tex = tables_dir / "full_50k_summary.tex"
    full_tex.write_text(
        _df_to_latex_table(
            pd.DataFrame(tex_rows_full),
            caption=f"Full Experimental Performance, Resource, and Energy Summary at $n = {max_n:,}$ (Mean $\\pm$ Std across 5 Seeds)",
            label="tab:full_50k_summary",
            wide=True,
        ),
        encoding="utf-8",
    )
    exported["full_50k_tex"] = full_tex

    # 2. Scaling summary (all model x n conditions) + scaling fits
    scaling_cols = [
        "model",
        "subset_size",
        "n_seeds",
        "test_accuracy_pct_mean",
        "test_accuracy_pct_std",
        "test_macro_f1_pct_mean",
        "test_macro_f1_pct_std",
        "train_wall_time_s_mean",
        "train_wall_time_s_std",
        "infer_wall_time_s_mean",
        "infer_wall_time_s_std",
        "infer_latency_ms_per_sample_mean",
        "infer_latency_ms_per_sample_std",
        "train_peak_ram_mb_mean",
        "train_peak_ram_mb_std",
        "train_peak_vram_allocated_mb_mean",
        "train_peak_vram_allocated_mb_std",
        "train_mean_power_w_mean",
        "train_mean_power_w_std",
        "train_energy_nvml_j_mean",
        "train_energy_nvml_j_std",
        "train_energy_nvml_wh_mean",
        "train_energy_nvml_wh_std",
        "train_codecarbon_energy_j_mean",
        "train_codecarbon_energy_j_std",
        "train_codecarbon_co2_g_mean",
        "train_codecarbon_co2_g_std",
        "infer_energy_nvml_j_mean",
        "infer_energy_nvml_j_std",
        "infer_energy_mj_per_sample_mean",
        "infer_energy_mj_per_sample_std",
    ]
    scaling_csv_df = agg_df[[c for c in scaling_cols if c in agg_df.columns]]
    scaling_csv = tables_dir / "scaling_summary.csv"
    scaling_csv_df.to_csv(scaling_csv, index=False)
    exported["scaling_csv"] = scaling_csv

    md_rows_scale = []
    tex_rows_scale = []
    for _, r in agg_df.iterrows():
        md_rows_scale.append(
            {
                "Model": r["model"],
                "n": int(r["subset_size"]),
                "Acc (%)": fmt_pm(r["test_accuracy_pct_mean"], r["test_accuracy_pct_std"], 2),
                "Macro F1 (%)": fmt_pm(r["test_macro_f1_pct_mean"], r["test_macro_f1_pct_std"], 2),
                "Train Time (s)": fmt_pm(r["train_wall_time_s_mean"], r["train_wall_time_s_std"], 2),
                "Peak VRAM (MB)": fmt_pm(r["train_peak_vram_allocated_mb_mean"], r["train_peak_vram_allocated_mb_std"], 1),
                "Peak RAM (MB)": fmt_pm(r["train_peak_ram_mb_mean"], r["train_peak_ram_mb_std"], 1),
                "Train Power (W)": fmt_pm(r["train_mean_power_w_mean"], r["train_mean_power_w_std"], 2),
                "Train NVML (J)": fmt_pm(r["train_energy_nvml_j_mean"], r["train_energy_nvml_j_std"], 1),
                "Train CC (J)": fmt_pm(r["train_codecarbon_energy_j_mean"], r["train_codecarbon_energy_j_std"], 1),
                "Infer 10k (J)": fmt_pm(r["infer_energy_nvml_j_mean"], r["infer_energy_nvml_j_std"], 2),
            }
        )
        tex_rows_scale.append(
            {
                "Model": r["model"],
                "n": f"{int(r['subset_size']):,}",
                "Acc (%)": fmt_pm_tex(r["test_accuracy_pct_mean"], r["test_accuracy_pct_std"], 2),
                "Train T (s)": fmt_pm_tex(r["train_wall_time_s_mean"], r["train_wall_time_s_std"], 2),
                "VRAM (MB)": fmt_pm_tex(r["train_peak_vram_allocated_mb_mean"], r["train_peak_vram_allocated_mb_std"], 1),
                "Train E_NVML (J)": fmt_pm_tex(r["train_energy_nvml_j_mean"], r["train_energy_nvml_j_std"], 1),
                "Train E_CC (J)": fmt_pm_tex(r["train_codecarbon_energy_j_mean"], r["train_codecarbon_energy_j_std"], 1),
            }
        )

    scaling_md_text = "# Dataset Scaling Summary (mean ± std across seeds)\n\n" + _df_to_markdown_table(
        pd.DataFrame(md_rows_scale)
    )
    if not fit_df.empty:
        fit_csv = tables_dir / "scaling_fits.csv"
        fit_df.to_csv(fit_csv, index=False)
        exported["scaling_fits_csv"] = fit_csv
        fit_md_df = pd.DataFrame(
            [
                {
                    "Model": r["model"],
                    "Metric": r["metric_label"],
                    "Linear Slope": f"{r['linear_slope']:.4e}",
                    "Linear R^2": "const" if pd.isna(r["linear_r2"]) else f"{r['linear_r2']:.4f}",
                    "Power Alpha": f"{r['power_exponent_alpha']:.4f}",
                    "Power R^2 (lin)": "const" if pd.isna(r["power_r2_linear"]) else f"{r['power_r2_linear']:.4f}",
                    "Pearson r": "const" if pd.isna(r["pearson_r"]) else f"{r['pearson_r']:.4f}",
                    "Spearman rho": "const" if pd.isna(r["spearman_rho"]) else f"{r['spearman_rho']:.4f}",
                }
                for _, r in fit_df.iterrows()
            ]
        )
        scaling_md_text += "\n## Linear & Power-Law Scaling Fits vs Dataset Size n\n\n" + _df_to_markdown_table(fit_md_df)

    if not cross_df.empty:
        cross_csv = tables_dir / "complexity_correlations.csv"
        cross_df.to_csv(cross_csv, index=False)
        exported["complexity_correlations_csv"] = cross_csv
        cross_md_df = pd.DataFrame(
            [
                {
                    "Predictor": r["predictor_label"],
                    "Response": r["response_label"],
                    "Mean R^2": f"{r['mean_r2']:.4f}",
                    "Mean Pearson r": f"{r['mean_pearson_r']:.4f}",
                    "Mean Spearman rho": f"{r['mean_spearman_rho']:.4f}",
                    "All-Runs Pearson r": f"{r['all_runs_pearson_r']:.4f}",
                    "All-Runs Spearman rho": f"{r['all_runs_spearman_rho']:.4f}",
                }
                for _, r in cross_df.iterrows()
            ]
        )
        scaling_md_text += f"\n## Cross-Model Complexity Fits at n={max_n}\n\n" + _df_to_markdown_table(cross_md_df)

    if not val_df.empty:
        val_csv = tables_dir / "nvml_validation.csv"
        val_df.to_csv(val_csv, index=False)
        exported["nvml_validation_csv"] = val_csv
        scaling_md_text += "\n## NVML Energy vs P_avg * T & CodeCarbon Validation\n\n" + _df_to_markdown_table(
            val_df.round(5)
        )

    scaling_md = tables_dir / "scaling_summary.md"
    scaling_md.write_text(scaling_md_text, encoding="utf-8")
    exported["scaling_md"] = scaling_md

    scaling_tex_text = _df_to_latex_table(
        pd.DataFrame(tex_rows_scale),
        caption="Dataset Size Scaling Across All Four Architectures (Mean $\\pm$ Std across 5 Seeds)",
        label="tab:scaling_summary",
        wide=True,
    )
    if not fit_df.empty:
        fit_tex_rows = [
            {
                "Model": r["model"],
                "Metric": r["metric_label"],
                "Slope": f"{r['linear_slope']:.3e}",
                "Lin $R^2$": "---" if pd.isna(r["linear_r2"]) else f"{r['linear_r2']:.4f}",
                "$\\alpha$": f"{r['power_exponent_alpha']:.3f}",
                "Pow $R^2$": "---" if pd.isna(r["power_r2_linear"]) else f"{r['power_r2_linear']:.4f}",
                "Pearson $r$": "---" if pd.isna(r["pearson_r"]) else f"{r['pearson_r']:.4f}",
            }
            for _, r in fit_df.iterrows()
        ]
        scaling_tex_text += "\n" + _df_to_latex_table(
            pd.DataFrame(fit_tex_rows),
            caption="Empirical Linear ($y = an + b$) and Power-Law ($y = cn^{\\alpha}$) Scaling Fits vs.\\ Dataset Size $n$",
            label="tab:scaling_fits",
            wide=True,
        )
    scaling_tex = tables_dir / "scaling_summary.tex"
    scaling_tex.write_text(scaling_tex_text, encoding="utf-8")
    exported["scaling_tex"] = scaling_tex

    # 3. Efficiency & Trade-off table at max_n
    eff_cols = [
        "model",
        "subset_size",
        "parameters_mean",
        "model_size_mb_mean",
        "total_macs_mean",
        "total_flops_mean",
        "flops_per_param_mean",
        "test_accuracy_pct_mean",
        "test_accuracy_pct_std",
        "test_macro_f1_pct_mean",
        "test_macro_f1_pct_std",
        "train_wall_time_s_mean",
        "train_wall_time_s_std",
        "infer_latency_ms_per_sample_mean",
        "infer_latency_ms_per_sample_std",
        "train_energy_nvml_j_mean",
        "train_energy_nvml_j_std",
        "train_energy_nvml_wh_mean",
        "train_energy_nvml_wh_std",
        "infer_energy_nvml_j_mean",
        "infer_energy_nvml_j_std",
        "infer_energy_mj_per_sample_mean",
        "infer_energy_mj_per_sample_std",
        "acc_pct_per_train_j_mean",
        "acc_pct_per_train_j_std",
        "f1_pct_per_train_wh_mean",
        "f1_pct_per_train_wh_std",
        "train_samples_per_j_mean",
        "train_samples_per_j_std",
        "infer_samples_per_j_mean",
        "infer_samples_per_j_std",
        "acc_pct_per_train_s_mean",
        "acc_pct_per_train_s_std",
    ]
    eff_csv_df = df_max[[c for c in eff_cols if c in df_max.columns]]
    eff_csv = tables_dir / "efficiency_tradeoff.csv"
    eff_csv_df.to_csv(eff_csv, index=False)
    exported["efficiency_csv"] = eff_csv

    md_rows_eff = []
    tex_rows_eff = []
    for _, r in df_max.iterrows():
        md_rows_eff.append(
            {
                "Model": r["model"],
                "Params": f"{int(round(r['parameters_mean'])):,}",
                "Size (MiB)": f"{r['model_size_mb_mean']:.4f}",
                "FLOPs (M)": f"{r['total_flops_mean'] / 1e6:.2f}",
                "FLOPs/Param": f"{r['flops_per_param_mean']:.2f}",
                "Acc (%)": fmt_pm(r["test_accuracy_pct_mean"], r["test_accuracy_pct_std"], 2),
                "Train E (J)": fmt_pm(r["train_energy_nvml_j_mean"], r["train_energy_nvml_j_std"], 1),
                "Infer (ms/img)": fmt_pm(r["infer_latency_ms_per_sample_mean"], r["infer_latency_ms_per_sample_std"], 4),
                "Infer (mJ/img)": fmt_pm(r["infer_energy_mj_per_sample_mean"], r["infer_energy_mj_per_sample_std"], 4),
                "Acc%/J (Train)": fmt_pm(r["acc_pct_per_train_j_mean"], r["acc_pct_per_train_j_std"], 4),
                "F1%/Wh (Train)": fmt_pm(r["f1_pct_per_train_wh_mean"], r["f1_pct_per_train_wh_std"], 1),
                "Train Img/J": fmt_pm(r["train_samples_per_j_mean"], r["train_samples_per_j_std"], 1),
                "Infer Img/J": fmt_pm(r["infer_samples_per_j_mean"], r["infer_samples_per_j_std"], 1),
            }
        )
        tex_rows_eff.append(
            {
                "Model": r["model"],
                "Params": f"{int(round(r['parameters_mean'])):,}",
                "FLOPs (M)": f"{r['total_flops_mean'] / 1e6:.2f}",
                "Acc (%)": fmt_pm_tex(r["test_accuracy_pct_mean"], r["test_accuracy_pct_std"], 2),
                "Train E (J)": fmt_pm_tex(r["train_energy_nvml_j_mean"], r["train_energy_nvml_j_std"], 1),
                "Acc%/J": fmt_pm_tex(r["acc_pct_per_train_j_mean"], r["acc_pct_per_train_j_std"], 4),
                "F1%/Wh": fmt_pm_tex(r["f1_pct_per_train_wh_mean"], r["f1_pct_per_train_wh_std"], 1),
                "Train Img/J": fmt_pm_tex(r["train_samples_per_j_mean"], r["train_samples_per_j_std"], 1),
                "Infer Img/J": fmt_pm_tex(r["infer_samples_per_j_mean"], r["infer_samples_per_j_std"], 1),
            }
        )

    eff_md = tables_dir / "efficiency_tradeoff.md"
    eff_md.write_text(
        f"# Performance-Computational-Energy Efficiency Trade-Off at n={max_n} (mean ± std across {int(df_max['n_seeds'].iloc[0])} seeds)\n\n"
        + _df_to_markdown_table(pd.DataFrame(md_rows_eff)),
        encoding="utf-8",
    )
    exported["efficiency_md"] = eff_md

    eff_tex = tables_dir / "efficiency_tradeoff.tex"
    eff_tex.write_text(
        _df_to_latex_table(
            pd.DataFrame(tex_rows_eff),
            caption=f"Computational Cost, Energy, and Accuracy-per-Joule Efficiency Trade-Off at $n = {max_n:,}$ (Mean $\\pm$ Std)",
            label="tab:efficiency_tradeoff",
            wide=True,
        ),
        encoding="utf-8",
    )
    exported["efficiency_tex"] = eff_tex

    return exported


def _save_fig(fig: plt.Figure, figures_dir: Path, stem: str) -> tuple[Path, Path]:
    """Save a matplotlib figure as both 300 DPI PNG and vector PDF."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    png_path = figures_dir / f"{stem}.png"
    pdf_path = figures_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return png_path, pdf_path


def plot_fig1_scaling_curves(agg_df: pd.DataFrame, figures_dir: Path) -> tuple[Path, Path]:
    """2x2 IEEE scaling curves vs dataset size n with +/- 1 std error bars."""
    configure_ieee_style()
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.2), sharex=True)
    ax_time, ax_mem, ax_energy, ax_perf = axes.flat

    available_models = [m for m in MODEL_ORDER if m in agg_df["model"].unique()]
    x_ticks = sorted(agg_df["subset_size"].unique())
    x_labels = [f"{int(n // 1000)}k" for n in x_ticks]

    for model in available_models:
        sub = agg_df[agg_df["model"] == model].sort_values("subset_size")
        st = MODEL_STYLES[model]
        x = sub["subset_size"].to_numpy(dtype=float)

        # (a) Training Time (s)
        ax_time.errorbar(
            x,
            sub["train_wall_time_s_mean"],
            yerr=sub["train_wall_time_s_std"],
            color=st["color"],
            marker=st["marker"],
            linestyle=st["linestyle"],
            linewidth=1.8,
            markersize=5.5,
            capsize=3,
            label=st["label"],
        )

        # (b) Peak VRAM Allocated (solid) & Peak Process RAM (dashed) on log y-axis
        ax_mem.errorbar(
            x,
            sub["train_peak_vram_allocated_mb_mean"],
            yerr=sub["train_peak_vram_allocated_mb_std"],
            color=st["color"],
            marker=st["marker"],
            linestyle="-",
            linewidth=1.8,
            markersize=5.5,
            capsize=3,
        )
        ax_mem.errorbar(
            x,
            sub["train_peak_ram_mb_mean"],
            yerr=sub["train_peak_ram_mb_std"],
            color=st["color"],
            marker=st["marker"],
            linestyle="--",
            linewidth=1.3,
            markersize=4.5,
            alpha=0.75,
            capsize=2.5,
        )

        # (c) Training Energy (J): NVML GPU (solid) & CodeCarbon System (dashed) on log y-axis
        ax_energy.errorbar(
            x,
            sub["train_energy_nvml_j_mean"],
            yerr=sub["train_energy_nvml_j_std"],
            color=st["color"],
            marker=st["marker"],
            linestyle="-",
            linewidth=1.8,
            markersize=5.5,
            capsize=3,
        )
        ax_energy.errorbar(
            x,
            sub["train_codecarbon_energy_j_mean"],
            yerr=sub["train_codecarbon_energy_j_std"],
            color=st["color"],
            marker=st["marker"],
            linestyle="--",
            linewidth=1.3,
            markersize=4.5,
            alpha=0.75,
            capsize=2.5,
        )

        # (d) Test Accuracy % (solid) & Macro F1 % (dashed)
        ax_perf.errorbar(
            x,
            sub["test_accuracy_pct_mean"],
            yerr=sub["test_accuracy_pct_std"],
            color=st["color"],
            marker=st["marker"],
            linestyle="-",
            linewidth=1.8,
            markersize=5.5,
            capsize=3,
        )
        ax_perf.errorbar(
            x,
            sub["test_macro_f1_pct_mean"],
            yerr=sub["test_macro_f1_pct_std"],
            color=st["color"],
            marker=st["marker"],
            linestyle=":",
            linewidth=1.4,
            markersize=4.5,
            alpha=0.8,
            capsize=2.5,
        )

    ax_time.set_title("(a) Training Time vs. Dataset Size $n$")
    ax_time.set_ylabel("Training Wall-Clock Time (s)")

    ax_mem.set_title("(b) Peak GPU VRAM & Host RAM vs. $n$")
    ax_mem.set_ylabel("Memory Footprint (MB, log scale)")
    ax_mem.set_yscale("log")
    # Inline legend inside (b) distinguishing solid vs dashed line styles
    mem_handles = [
        plt.Line2D([0], [0], color="#444444", linestyle="-", linewidth=1.8, label="Peak VRAM Alloc"),
        plt.Line2D([0], [0], color="#444444", linestyle="--", linewidth=1.4, alpha=0.8, label="Peak Host RAM"),
    ]
    ax_mem.legend(handles=mem_handles, loc="center right", frameon=True, framealpha=0.92, fontsize=8.0)

    ax_energy.set_title("(c) Training Energy (NVML & CodeCarbon) vs. $n$")
    ax_energy.set_ylabel("Training Energy (J, log scale)")
    ax_energy.set_yscale("log")
    energy_handles = [
        plt.Line2D([0], [0], color="#444444", linestyle="-", linewidth=1.8, label="NVML GPU Energy"),
        plt.Line2D([0], [0], color="#444444", linestyle="--", linewidth=1.4, alpha=0.8, label="CodeCarbon System"),
    ]
    ax_energy.legend(handles=energy_handles, loc="lower right", frameon=True, framealpha=0.92, fontsize=8.0)

    ax_perf.set_title("(d) Test Accuracy & Macro F1 vs. $n$")
    ax_perf.set_ylabel("Score (%)")
    perf_handles = [
        plt.Line2D([0], [0], color="#444444", linestyle="-", linewidth=1.8, label="Test Accuracy"),
        plt.Line2D([0], [0], color="#444444", linestyle=":", linewidth=1.5, alpha=0.85, label="Macro F1"),
    ]
    ax_perf.legend(handles=perf_handles, loc="lower right", frameon=True, framealpha=0.92, fontsize=8.0)

    for ax in (ax_energy, ax_perf):
        ax.set_xlabel("Training Subset Size $n$ (CIFAR-10 samples)")
        ax.set_xticks(x_ticks)
        ax.set_xticklabels(x_labels)

    handles, labels = ax_time.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=len(available_models),
        frameon=True,
        framealpha=0.95,
        bbox_to_anchor=(0.5, 1.01),
        fontsize=9.5,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    return _save_fig(fig, figures_dir, "fig1_scaling_curves")


def plot_fig2_train_vs_infer_breakdown(agg_df: pd.DataFrame, figures_dir: Path) -> tuple[Path, Path]:
    """Grouped bar chart comparing Train vs Inference Time, VRAM, and Energy at largest n."""
    configure_ieee_style()
    max_n = int(agg_df["subset_size"].max())
    sub = agg_df[agg_df["subset_size"] == max_n].set_index("model")
    models = [m for m in MODEL_ORDER if m in sub.index]
    x = np.arange(len(models))
    width = 0.36

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.1))
    panels = [
        (
            axes[0],
            f"(a) Time Breakdown ($n={max_n:,}$)",
            "Wall-Clock Time (s, log scale)",
            "train_wall_time_s",
            "infer_wall_time_s",
            "Training (10 epochs)",
            "Inference (1× 10k test)",
            True,
        ),
        (
            axes[1],
            f"(b) Peak GPU VRAM ($n={max_n:,}$)",
            "Peak VRAM Allocated (MB)",
            "train_peak_vram_allocated_mb",
            "infer_peak_vram_allocated_mb",
            "Training (B=128)",
            "Inference (B=128)",
            False,
        ),
        (
            axes[2],
            f"(c) NVML GPU Energy ($n={max_n:,}$)",
            "NVML Energy (J, log scale)",
            "train_energy_nvml_j",
            "infer_energy_nvml_j",
            "Training (10 epochs)",
            "Inference (1× 10k test)",
            True,
        ),
    ]

    for ax, title, ylabel, train_col, infer_col, train_lbl, infer_lbl, use_log in panels:
        tr_m = np.array([sub.loc[m, f"{train_col}_mean"] for m in models], dtype=float)
        tr_s = np.array([sub.loc[m, f"{train_col}_std"] for m in models], dtype=float)
        in_m = np.array([sub.loc[m, f"{infer_col}_mean"] for m in models], dtype=float)
        in_s = np.array([sub.loc[m, f"{infer_col}_std"] for m in models], dtype=float)

        b1 = ax.bar(
            x - width / 2,
            tr_m,
            width,
            yerr=tr_s,
            capsize=3,
            color=SECONDARY_COLORS["train"],
            edgecolor="#222222",
            linewidth=0.6,
            label=train_lbl,
        )
        b2 = ax.bar(
            x + width / 2,
            in_m,
            width,
            yerr=in_s,
            capsize=3,
            color=SECONDARY_COLORS["infer"],
            edgecolor="#222222",
            linewidth=0.6,
            label=infer_lbl,
        )
        if use_log:
            ax.set_yscale("log")
            ymax = max(np.max(tr_m + tr_s), np.max(in_m + in_s)) * 3.5
            ymin = max(min(np.min(tr_m), np.min(in_m)) * 0.45, 1e-3)
            ax.set_ylim(ymin, ymax)
        else:
            ymax = max(np.max(tr_m + tr_s), np.max(in_m + in_s)) * 1.22
            ax.set_ylim(0, ymax)

        for bar_group, errs in ((b1, tr_s), (b2, in_s)):
            for bar, err in zip(bar_group, errs):
                val = bar.get_height()
                txt = f"{val:.1f}" if val >= 10 else f"{val:.2f}"
                top = val + err
                y_pos = top * 1.16 if use_log else top + ymax * 0.02
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    y_pos,
                    txt,
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )

        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(models)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
        frameon=True,
        framealpha=0.95,
        bbox_to_anchor=(0.5, 1.03),
        fontsize=9.2,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.91])
    return _save_fig(fig, figures_dir, "fig2_train_vs_infer_breakdown")


def _pareto_frontier_indices(xs: np.ndarray, ys: np.ndarray) -> list[int]:
    """Return indices forming the Pareto frontier (minimize x, maximize y)."""
    order = np.argsort(xs)
    frontier: list[int] = []
    best_y = -np.inf
    for idx in order:
        if ys[idx] >= best_y:
            frontier.append(int(idx))
            best_y = float(ys[idx])
    return frontier


def plot_fig3_tradeoff_pareto(agg_df: pd.DataFrame, figures_dir: Path) -> tuple[Path, Path]:
    """1x3 Pareto trade-off scatter plots at largest n."""
    configure_ieee_style()
    max_n = int(agg_df["subset_size"].max())
    sub = agg_df[agg_df["subset_size"] == max_n].set_index("model")
    models = [m for m in MODEL_ORDER if m in sub.index]

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.2))
    ax1, ax2, ax3 = axes

    acc = np.array([sub.loc[m, "test_accuracy_pct_mean"] for m in models], dtype=float)
    acc_std = np.array([sub.loc[m, "test_accuracy_pct_std"] for m in models], dtype=float)
    e_tr = np.array([sub.loc[m, "train_energy_nvml_j_mean"] for m in models], dtype=float)
    e_tr_std = np.array([sub.loc[m, "train_energy_nvml_j_std"] for m in models], dtype=float)
    lat = np.array([sub.loc[m, "infer_latency_ms_per_sample_mean"] for m in models], dtype=float)
    lat_std = np.array([sub.loc[m, "infer_latency_ms_per_sample_std"] for m in models], dtype=float)
    flops_m = np.array([sub.loc[m, "total_flops_mean"] / 1e6 for m in models], dtype=float)
    params = np.array([sub.loc[m, "parameters_mean"] for m in models], dtype=float)

    # Bubble sizes proportional to parameters (with visible floor for SmallCNN=20k)
    sizes = 80.0 + 360.0 * (params / np.max(params))

    # Panel (a): Accuracy vs Training Energy (bubble size = Parameters)
    pf_a = _pareto_frontier_indices(e_tr, acc)
    ax1.plot(e_tr[pf_a], acc[pf_a], color="#444444", linestyle="--", linewidth=1.2, zorder=1, label="Pareto Frontier")
    offsets_a = {
        "MLP": (12, 18, "left"),
        "SmallCNN": (12, -16, "left"),
        "MediumCNN": (-14, 16, "right"),
        "DeepCNN": (-16, -24, "right"),
    }
    for i, m in enumerate(models):
        st = MODEL_STYLES[m]
        ax1.errorbar(
            e_tr[i], acc[i], xerr=e_tr_std[i], yerr=acc_std[i],
            fmt="none", ecolor=st["color"], alpha=0.65, capsize=3, zorder=2,
        )
        ax1.scatter(
            e_tr[i], acc[i], s=sizes[i], color=st["color"], edgecolors="#222222",
            linewidth=0.9, alpha=0.88, zorder=3, label=m,
        )
        ox, oy, ha = offsets_a.get(m, (8, 10, "left"))
        ax1.annotate(
            f"{m}\n({params[i]/1e6:.2f}M)" if params[i] >= 1e5 else f"{m}\n({params[i]/1e3:.1f}k)",
            (e_tr[i], acc[i]),
            xytext=(ox, oy),
            textcoords="offset points",
            fontsize=7.8,
            ha=ha,
            va="center",
        )
    ax1.set_title("(a) Accuracy vs. Train Energy (Size = Params)")
    ax1.set_xlabel("Training NVML Energy (J, log scale)")
    ax1.set_ylabel("Test Accuracy (%)")
    ax1.set_xscale("log")
    ax1.margins(x=0.28, y=0.22)

    # Panel (b): Accuracy vs Inference Latency (ms/sample)
    pf_b = _pareto_frontier_indices(lat, acc)
    ax2.plot(lat[pf_b], acc[pf_b], color="#444444", linestyle="--", linewidth=1.2, zorder=1)
    offsets_b = {
        "MLP": (12, 10, "left"),
        "SmallCNN": (12, -12, "left"),
        "MediumCNN": (-10, 12, "right"),
        "DeepCNN": (-10, -14, "right"),
    }
    for i, m in enumerate(models):
        st = MODEL_STYLES[m]
        ax2.errorbar(
            lat[i], acc[i], xerr=lat_std[i], yerr=acc_std[i],
            fmt=st["marker"], color=st["color"], markersize=7.5,
            markeredgecolor="#222222", capsize=3, zorder=3,
        )
        ox, oy, ha = offsets_b.get(m, (8, 10, "left"))
        ax2.annotate(
            m, (lat[i], acc[i]), xytext=(ox, oy),
            textcoords="offset points", fontsize=8.0, ha=ha, va="center",
        )
    ax2.set_title("(b) Accuracy vs. Inference Latency")
    ax2.set_xlabel("Inference Latency (ms / sample)")
    ax2.set_ylabel("Test Accuracy (%)")
    ax2.margins(x=0.24, y=0.20)

    # Panel (c): Training NVML Energy vs Analytical FLOPs (M)
    offsets_c = {
        "MLP": (12, 12, "left"),
        "SmallCNN": (10, -13, "left"),
        "MediumCNN": (-12, -18, "right"),
        "DeepCNN": (-14, 16, "right"),
    }
    for i, m in enumerate(models):
        st = MODEL_STYLES[m]
        ax3.errorbar(
            flops_m[i], e_tr[i], yerr=e_tr_std[i],
            fmt="none", ecolor=st["color"], alpha=0.65, capsize=3, zorder=2,
        )
        ax3.scatter(
            flops_m[i], e_tr[i], s=sizes[i], color=st["color"], edgecolors="#222222",
            linewidth=0.9, alpha=0.88, zorder=3,
        )
        # Put higher-energy model label above and lower-energy model label below for MediumCNN/DeepCNN
        if m in ("MediumCNN", "DeepCNN"):
            e_med = sub.loc["MediumCNN", "train_energy_nvml_j_mean"] if "MediumCNN" in sub.index else e_tr[i]
            e_deep = sub.loc["DeepCNN", "train_energy_nvml_j_mean"] if "DeepCNN" in sub.index else e_tr[i]
            if m == "MediumCNN":
                ox, oy, ha = (-12, 16, "right") if e_med >= e_deep else (-12, -18, "right")
            else:
                ox, oy, ha = (-14, 16, "right") if e_deep > e_med else (-14, -18, "right")
        else:
            ox, oy, ha = offsets_c.get(m, (10, 10, "left"))
        ax3.annotate(
            m, (flops_m[i], e_tr[i]), xytext=(ox, oy),
            textcoords="offset points", fontsize=8.0, ha=ha, va="center",
        )
    ax3.set_title("(c) Training Energy vs. Model FLOPs")
    ax3.set_xlabel("Forward FLOPs per Sample (M, log scale)")
    ax3.set_ylabel("Training NVML Energy (J, log scale)")
    ax3.set_xscale("log")
    ax3.set_yscale("log")
    ax3.margins(x=0.28, y=0.25)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=len(labels),
        frameon=True,
        framealpha=0.95,
        bbox_to_anchor=(0.5, 1.03),
        fontsize=8.8,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.91])
    return _save_fig(fig, figures_dir, "fig3_tradeoff_pareto")


def _find_trace_file(traces_dir: Path, model: str, phase: str) -> Path | None:
    """Locate representative trace CSV (prefer n=50000 seed=42, fallback to any matching)."""
    preferred = traces_dir / f"{model}_n50000_s42_{phase}.csv"
    if preferred.exists():
        return preferred
    matches = sorted(traces_dir.glob(f"{model}_*_{phase}.csv"))
    if matches:
        return matches[0]
    dry_matches = sorted((traces_dir / "dry_run").glob(f"{model}_*_{phase}.csv"))
    return dry_matches[0] if dry_matches else None


def plot_fig4_power_energy_validation(
    raw_df: pd.DataFrame,
    agg_df: pd.DataFrame,
    val_df: pd.DataFrame,
    traces_dir: Path,
    figures_dir: Path,
) -> tuple[Path, Path]:
    """2x2 power trace, E_NVML vs P_avg*T validation, and CodeCarbon CO2eq comparison."""
    configure_ieee_style()
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.2))
    ax_pt, ax_pi, ax_val, ax_cc = axes.flat

    available_models = [m for m in MODEL_ORDER if m in raw_df["model"].unique()]

    # (a) Training Instantaneous Power Trace P(t)
    trace_n_label = ""
    for model in available_models:
        tf = _find_trace_file(traces_dir, model, "train")
        if tf is None:
            continue
        if not trace_n_label and "_n50000_" in tf.name:
            trace_n_label = " ($n=50{,}000$, Seed 42)"
        elif not trace_n_label and "_n5000_" in tf.name:
            trace_n_label = " ($n=5{,}000$, Seed 42)"
        tdf = pd.read_csv(tf)
        st = MODEL_STYLES[model]
        ax_pt.plot(
            tdf["t_s"],
            tdf["power_w"],
            color=st["color"],
            linestyle="-",
            linewidth=1.35,
            alpha=0.9,
            label=model,
        )
    ax_pt.set_title(f"(a) Training GPU Power $P(t)${trace_n_label}")
    ax_pt.set_xlabel("Elapsed Time $t$ (s)")
    ax_pt.set_ylabel("GPU Power Draw (W)")

    # (b) Inference Instantaneous Power Trace P(t)
    for model in available_models:
        tf = _find_trace_file(traces_dir, model, "infer")
        if tf is None:
            continue
        tdf = pd.read_csv(tf)
        st = MODEL_STYLES[model]
        ax_pi.plot(
            tdf["t_s"],
            tdf["power_w"],
            color=st["color"],
            linestyle="-",
            linewidth=1.35,
            alpha=0.9,
            label=model,
        )
    ax_pi.set_title("(b) Inference (10× Test Pass) GPU Power $P(t)$")
    ax_pi.set_xlabel("Elapsed Time $t$ (s)")
    ax_pi.set_ylabel("GPU Power Draw (W)")

    # (c) E_NVML vs P_avg * T Validation across all runs (Train + Infer)
    e_tr_nvml = raw_df["train_energy_nvml_j"].to_numpy(dtype=float)
    e_tr_pt = raw_df["train_p_avg_times_t_j"].to_numpy(dtype=float)
    e_in_nvml = raw_df["infer_total_energy_nvml_j"].to_numpy(dtype=float)
    e_in_pt = raw_df["infer_total_p_avg_times_t_j"].to_numpy(dtype=float)

    ax_val.scatter(
        e_tr_pt, e_tr_nvml, s=26, color=SECONDARY_COLORS["train"],
        alpha=0.8, edgecolors="#222222", linewidth=0.4, label="Train Runs",
    )
    ax_val.scatter(
        e_in_pt, e_in_nvml, s=26, marker="^", color=SECONDARY_COLORS["infer"],
        alpha=0.8, edgecolors="#222222", linewidth=0.4, label="Infer (10×) Runs",
    )
    all_vals = np.concatenate([e_tr_nvml, e_tr_pt, e_in_nvml, e_in_pt])
    lo, hi = float(np.min(all_vals)) * 0.8, float(np.max(all_vals)) * 1.25
    ax_val.plot([lo, hi], [lo, hi], color=SECONDARY_COLORS["identity"], linestyle="--", linewidth=1.2, label="$y = x$")
    ax_val.set_xscale("log")
    ax_val.set_yscale("log")
    ax_val.set_xlim(lo, hi)
    ax_val.set_ylim(lo, hi)

    tr_diff = float(val_df.loc[val_df["phase"] == "train", "mean_rel_diff_pct"].iloc[0])
    in_diff = float(val_df.loc[val_df["phase"] == "infer_10x", "mean_rel_diff_pct"].iloc[0])
    tr_r2 = float(val_df.loc[val_df["phase"] == "train", "nvml_vs_pt_r2"].iloc[0])
    ax_val.text(
        0.04,
        0.74,
        f"Train mean diff: {tr_diff:.2f}%\nInfer mean diff: {in_diff:.2f}%\nTrain $R^2$: {tr_r2:.5f}",
        transform=ax_val.transAxes,
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.9, "edgecolor": "#CCCCCC"},
    )
    ax_val.set_title("(c) NVML Trapezoidal Energy vs. $P_{\\mathrm{avg}} \\cdot T$")
    ax_val.set_xlabel("$P_{\\mathrm{avg}} \\cdot T$ (J, log scale)")
    ax_val.set_ylabel("NVML Trapezoidal Energy $E_{\\mathrm{NVML}}$ (J, log scale)")
    ax_val.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8.0)

    # (d) NVML GPU vs CodeCarbon System Energy Breakdown + CO2eq at max_n
    max_n = int(agg_df["subset_size"].max())
    sub = agg_df[agg_df["subset_size"] == max_n].set_index("model")
    models = [m for m in MODEL_ORDER if m in sub.index]
    x = np.arange(len(models))
    width = 0.34

    nvml_j = np.array([sub.loc[m, "train_energy_nvml_j_mean"] for m in models], dtype=float)
    nvml_std = np.array([sub.loc[m, "train_energy_nvml_j_std"] for m in models], dtype=float)
    cc_gpu_j = np.array([sub.loc[m, "train_codecarbon_gpu_energy_j_mean"] for m in models], dtype=float)
    cc_cpu_j = np.array([sub.loc[m, "train_codecarbon_cpu_energy_j_mean"] for m in models], dtype=float)
    cc_ram_j = np.array([sub.loc[m, "train_codecarbon_ram_energy_j_mean"] for m in models], dtype=float)
    cc_tot_j = np.array([sub.loc[m, "train_codecarbon_energy_j_mean"] for m in models], dtype=float)
    cc_tot_std = np.array([sub.loc[m, "train_codecarbon_energy_j_std"] for m in models], dtype=float)
    co2_g = np.array([sub.loc[m, "train_codecarbon_co2_g_mean"] for m in models], dtype=float)

    ax_cc.bar(
        x - width / 2, nvml_j, width, yerr=nvml_std, capsize=3,
        color=SECONDARY_COLORS["nvml"], edgecolor="#222222", linewidth=0.6, label="NVML GPU",
    )
    ax_cc.bar(
        x + width / 2, cc_gpu_j, width,
        color="#56B4E9", edgecolor="#222222", linewidth=0.6, label="CC GPU",
    )
    ax_cc.bar(
        x + width / 2, cc_cpu_j, width, bottom=cc_gpu_j,
        color="#E69F00", edgecolor="#222222", linewidth=0.6, label="CC CPU",
    )
    ax_cc.bar(
        x + width / 2, cc_ram_j, width, bottom=cc_gpu_j + cc_cpu_j,
        yerr=cc_tot_std, capsize=3,
        color="#CC79A7", edgecolor="#222222", linewidth=0.6, label="CC RAM",
    )
    ymax_cc = max(np.max(nvml_j + nvml_std), np.max(cc_tot_j + cc_tot_std)) * 1.24
    ax_cc.set_ylim(0, ymax_cc)
    for i in range(len(models)):
        ax_cc.text(
            x[i] + width / 2,
            cc_tot_j[i] + cc_tot_std[i] + ymax_cc * 0.02,
            f"{co2_g[i]:.2f} g\nCO$_2$e",
            ha="center",
            va="bottom",
            fontsize=7.3,
        )
    ax_cc.set_title(f"(d) NVML GPU vs. CodeCarbon System & CO$_2$eq ($n={max_n:,}$)")
    ax_cc.set_ylabel("Training Energy (J)")
    ax_cc.set_xticks(x)
    ax_cc.set_xticklabels(models)
    ax_cc.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92, fontsize=7.6)

    handles, labels = ax_pt.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=len(labels),
        frameon=True,
        framealpha=0.95,
        bbox_to_anchor=(0.5, 1.01),
        fontsize=9.3,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    return _save_fig(fig, figures_dir, "fig4_power_energy_validation")


def run_analysis(
    input_csv: Path,
    traces_dir: Path,
    tables_dir: Path,
    figures_dir: Path,
) -> dict[str, Any]:
    """Execute end-to-end statistical aggregation, scaling fits, tables, and figures."""
    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    raw_df = pd.read_csv(input_csv)
    raw_df = add_derived_metrics(raw_df)

    agg_df = aggregate_by_model_and_size(raw_df)
    fit_df, cross_df = compute_scaling_fits(raw_df)
    val_df = compute_nvml_validation(raw_df)

    exported_tables = export_summary_tables(agg_df, fit_df, cross_df, val_df, tables_dir)

    fig1_png, fig1_pdf = plot_fig1_scaling_curves(agg_df, figures_dir)
    fig2_png, fig2_pdf = plot_fig2_train_vs_infer_breakdown(agg_df, figures_dir)
    fig3_png, fig3_pdf = plot_fig3_tradeoff_pareto(agg_df, figures_dir)
    fig4_png, fig4_pdf = plot_fig4_power_energy_validation(
        raw_df, agg_df, val_df, traces_dir, figures_dir
    )

    return {
        "n_rows": int(len(raw_df)),
        "n_groups": int(len(agg_df)),
        "tables": exported_tables,
        "figures": [
            fig1_png, fig1_pdf,
            fig2_png, fig2_pdf,
            fig3_png, fig3_pdf,
            fig4_png, fig4_pdf,
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze CSE303 experimental results and generate IEEE figures.")
    parser.add_argument("--input-csv", type=Path, default=RAW_RUNS_PATH)
    parser.add_argument("--traces-dir", type=Path, default=POWER_TRACES_DIR)
    parser.add_argument("--tables-dir", type=Path, default=SUMMARY_TABLES_DIR)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    args = parser.parse_args()

    summary = run_analysis(
        input_csv=args.input_csv,
        traces_dir=args.traces_dir,
        tables_dir=args.tables_dir,
        figures_dir=args.figures_dir,
    )
    print(f"Analyzed {summary['n_rows']} runs across {summary['n_groups']} (model, n) groups.")
    print("Exported tables:")
    for k, p in summary["tables"].items():
        print(f"  - {k}: {p}")
    print("Generated figures:")
    for p in summary["figures"]:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
