# CSE303 Algorithm Analysis — Empirical Complexity & Green AI Benchmark on CIFAR-10

> **Course Project:** *"Yapay Zekâ Algoritmalarında Zaman, Bellek, Enerji ve Performans Karmaşıklığının Deneysel Analizi"* (Empirical Analysis of Time, Memory, Energy, and Performance Complexity in AI Algorithms)
> **Track:** 2. Deep Learning Models (CIFAR-10)
> **Target Academic Format:** AISCI 2027 — IEEE Conference Paper Format (English)

## Overview

This repository implements a controlled, reproducible, multi-dimensional empirical complexity benchmark comparing four deep learning architectures—**MLP**, **SmallCNN**, **MediumCNN**, and **DeepCNN (`ResNetCIFAR`)**—on the CIFAR-10 image classification dataset ($60{,}000$ RGB $32\times 32$ images across $10$ classes).

Rather than evaluating predictive accuracy alone, every model is profiled across five stratified training subset sizes ($n \in \{5{,}000, 10{,}000, 20{,}000, 35{,}000, 50{,}000\}$) and five deterministic random seeds ($\{42, 123, 456, 789, 2026\}$; **$100$ total experimental runs**) with strictly isolated **training** ($10$ epochs) and **$10\times$ repeated test inference** ($100{,}000$ forward samples) measurements:

- **Time Complexity:** Wall-clock duration (`time.perf_counter` + `torch.cuda.synchronize`), normalized $1\times$ inference time, and per-sample latency ($\text{ms/sample}$).
- **Space Complexity:** Peak process host RAM (`psutil` $30\text{ ms}$ daemon), PyTorch CUDA peak allocated/reserved VRAM, and NVML VRAM.
- **Energy & Carbon Telemetry:** Continuous $30\text{ ms}$ NVIDIA Management Library (NVML) power trace trapezoidal integration ($E_{\text{NVML}} = \int P(t)\,dt$, validated against $P_{\text{avg}} \cdot T$ to $R^2 = 0.99999$) alongside CodeCarbon v3.3.3 (`TUR` grid) CPU/GPU/RAM energy and $\text{CO}_2\text{e}$ emissions.
- **Predictive Performance:** Test Accuracy, Macro Precision, Macro Recall, Macro F1-Score, and Macro OvR ROC-AUC.

## Group Members

1. **Taha Sezer** (`240609065`) — Data, Environment & Hardware Profiling Lead
2. **Yunus Emre Sayın** (`240609046`) — Deep Learning Models & Benchmark Execution Lead
3. **Levent Memiş** (`240609034`) — Statistical Analysis & Publication Figures Lead
4. **Ahmet Çerkezoğlu** (`240609062`) — Literature Review, Citation Verification & Theoretical Complexity Lead
5. **Ahmed Ferid Hotalak** (`240609003`) — Academic Paper Assembly, DOCX/PDF Generation & Submission Packaging Lead

*Department of Computer Engineering, Istanbul Health and Technology University, Istanbul, Türkiye*

## Experimental Hardware & Software Environment

Captured directly in [results/environment.json](results/environment.json):

- **OS:** Windows 10/11 (`Windows-10-10.0.26300-SP0`, AMD64)
- **CPU:** 13th Gen Intel(R) Core(TM) i7-13650HX ($14$ physical cores / $20$ logical threads, $2{,}600\text{ MHz}$)
- **System RAM:** $15.63\text{ GiB}$ ($16{,}003.21\text{ MB}$)
- **GPU:** NVIDIA GeForce RTX 4050 Laptop GPU ($6{,}140.5\text{ MB}$ / $6.0\text{ GB}$ VRAM, Compute Capability `8.9`, $20$ SMs, $115.0\text{ W}$ TDP limit, Driver `591.59`)
- **Python & Core Libraries:** CPython `3.11.9`, `torch==2.6.0+cu124` (CUDA `12.4`, cuDNN `90100`), `torchvision==0.21.0+cu124`, `scikit-learn==1.9.1`, `numpy==2.4.6`, `pandas==3.1.2`, `matplotlib==3.11.2`, `seaborn==0.13.2`, `scipy==1.17.1`, `codecarbon==3.3.3`, `psutil==7.2.2`, `nvidia-ml-py==13.620.70`, `python-docx==1.2.0`, `reportlab==5.1.3`, `PyMuPDF==2.2`

## Setup & Reproduction Commands

### 1. Environment Setup (`uv` + `.venv`)

```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

Verify CUDA and environment capture:

```powershell
.venv\Scripts\python.exe -m src.env_info
```

### 2. Run Benchmark Experiments

```powershell
# Generate deterministic stratified splits (results/splits/splits.json)
.venv\Scripts\python.exe -m src.data

# Optional 1-seed dry run at n=5,000
.venv\Scripts\python.exe -m src.run_experiments --dry-run

# Full 100-run benchmark (4 models x 5 subset sizes x 5 seeds, resumable)
.venv\Scripts\python.exe -m src.run_experiments
```

### 3. Statistical Analysis, Significance Tests, Ablations & Figures

```powershell
# Generate summary tables (mean ± std), scaling fits, and Figs. 1–4
.venv\Scripts\python.exe -m src.analyze_results

# Run Green AI ablations (FP16 AMP & CPU vs. GPU inference)
.venv\Scripts\python.exe -m src.run_ablations

# Compute paired 5-seed statistical tests, ablation summaries, and Fig. 5
.venv\Scripts\python.exe -m src.statistical_tests
```

### 4. Generate IEEE Word (DOCX), PDF Reports & Overleaf Bundle

```powershell
.venv\Scripts\python.exe -m src.build_reports
```

### 5. Run Automated Verification Suite (`pytest`)

```powershell
.venv\Scripts\python.exe -m pytest -v
```

## Repository Structure

```text
CSE303/
├── README.md
├── requirements.txt
├── src/
│   ├── config.py                   # Experiment constants, seeds, subset sizes, canonical paths
│   ├── data.py                     # CIFAR-10 normalization & deterministic stratified splits
│   ├── profiler.py                 # PhaseProfiler (Time, psutil RAM, CUDA/NVML VRAM & Energy, CodeCarbon)
│   ├── env_info.py                 # Hardware/software snapshot writer -> results/environment.json
│   ├── models.py                   # MLP, SmallCNN, MediumCNN, DeepCNN + exact MACs/FLOPs hooks
│   ├── run_experiments.py          # 100-run resumable benchmark runner
│   ├── run_ablations.py            # FP16 AMP (10 runs) & CPU-vs-GPU inference (20 runs) ablations
│   ├── analyze_results.py          # Mean ± std tables, scaling/correlation fits, Figs. 1–4
│   ├── statistical_tests.py        # Paired t-tests, Holm-Bonferroni, Wilcoxon, Cohen's d_z, Fig. 5
│   └── build_reports.py            # Generates IEEE DOCX/PDF reports and Overleaf ZIP bundle
├── tests/
│   ├── test_data.py                # Stratified splits, determinism, and DataLoader tests
│   ├── test_models.py              # Shape, parameter count, MACs/FLOPs, and gradient flow tests
│   ├── test_profiler.py            # CUDA PhaseProfiler NVML/CodeCarbon/RAM/VRAM telemetry test
│   └── test_results_integrity.py   # Environment, raw_runs.csv, summary tables, and ablation checks
├── results/
│   ├── environment.json            # Exact workstation & library telemetry
│   ├── splits/splits.json          # Deterministic stratified subset indices (25 splits)
│   ├── raw_runs.csv                # Full 100-run telemetry (100 rows x 87 columns, 0 NaNs)
│   ├── ablation_amp.csv            # FP16 AMP ablation runs (10 rows x 88 columns, 0 NaNs)
│   ├── ablation_cpu_vs_gpu.csv     # CPU vs. GPU inference runs (20 rows x 23 columns, 0 NaNs)
│   ├── power_traces/               # 30 ms NVML power traces (n=50,000, seed 42)
│   └── summary_tables/             # Aggregated CSV, Markdown, and LaTeX summary/ablation tables
├── paper/
│   ├── main.tex                    # Complete IEEEtran conference paper (LaTeX)
│   ├── references.bib              # 16 verified IEEEtran BibTeX entries
│   ├── sections/                   # related_work.tex and theory_complexity.tex
│   ├── figures/                    # 5 publication-grade 300-DPI PNG + vector PDF figures
│   ├── overleaf_bundle.zip         # Self-contained Overleaf LaTeX + figures ZIP
│   ├── CSE303_Project_Report_IEEE.docx
│   └── CSE303_Project_Report_IEEE.pdf
├── pyproject.toml                  # pytest configuration
└── docs/
    └── literature_matrix.md        # Structured synthesis of 7 reviewed PDFs + 9 foundational papers
```

## Summary Results at $n = 50{,}000$ (Mean $\pm$ Std across 5 Seeds)

| Model | Params | FLOPs (M) | Acc (%) | Macro F1 (%) | Train Time (s) | Infer 10k (s) | Peak VRAM (MB) | Train $E_{\text{NVML}}$ (J) | Infer $E_{\text{NVML}}$ (J) | Train $\text{CO}_2\text{e}$ (g) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **MLP** | 1,708,810 | 3.42 | $57.67 \pm 0.29$ | $57.44 \pm 0.24$ | $20.19 \pm 3.12$ | $0.214 \pm 0.012$ | $50.7 \pm 0.0$ | $314.2 \pm 77.8$ | $2.48 \pm 0.53$ | $0.1771 \pm 0.0382$ |
| **SmallCNN** | 20,138 | 11.40 | $57.95 \pm 0.33$ | $57.63 \pm 0.38$ | $23.94 \pm 0.35$ | $0.205 \pm 0.014$ | $94.4 \pm 0.0$ | $1099.1 \pm 4.3$ | $5.32 \pm 0.39$ | $0.2866 \pm 0.0128$ |
| **MediumCNN** | 1,148,874 | 306.45 | **$87.24 \pm 0.27$** | **$87.23 \pm 0.26$** | $138.20 \pm 8.27$ | $1.078 \pm 0.053$ | $312.4 \pm 0.0$ | $7131.1 \pm 341.3$ | $45.29 \pm 1.28$ | $1.3662 \pm 0.0232$ |
| **DeepCNN** | 2,797,610 | 279.83 | $84.92 \pm 0.36$ | $84.92 \pm 0.37$ | $176.34 \pm 48.11$ | $0.831 \pm 0.466$ | $350.5 \pm 0.0$ | $8818.4 \pm 1864.7$ | $38.28 \pm 15.39$ | $1.8485 \pm 0.3875$ |

### Key Findings

1. **FLOPs & Arithmetic Intensity Govern Energy (Not Parameter Count):** Total FLOPs predicts training NVML energy ($R^2 = 0.9458$) and inference energy ($R^2 = 0.9948$), whereas parameter count correlates weakly ($R^2 = 0.3525$ and $0.1946$). Despite $84.9\times$ fewer parameters, `SmallCNN` consumes $3.50\times$ more training GPU energy than `MLP` ($1{,}099.1\text{ J}$ vs. $314.2\text{ J}$) due to spatial weight reuse ($566.32$ vs. $2.00\text{ FLOPs/Param}$).
2. **Pareto Dominance of `MediumCNN`:** Under identical $10$-epoch budgets, `MediumCNN` achieves the top accuracy ($87.24\%$) and strictly Pareto-dominates `DeepCNN` ($84.92\%$) in training energy ($-19.1\%$), runtime ($-21.6\%$), peak VRAM ($-10.9\%$), and storage ($-58.9\%$).
3. **Near-Linear Scaling & $n$-Invariant VRAM:** Training time and energy scale near-linearly with $n$ ($\alpha \in [0.885, 1.151]$), while peak VRAM remains constant across $n \in [5\text{k}, 50\text{k}]$.
4. **NVML Integration Accuracy:** Trapezoidal NVML energy matches $P_{\text{avg}} \cdot T$ to $R^2 = 0.99999$ (mean relative difference $\le 0.22\%$) across all $200$ profiled phases.
5. **Paired Statistical Rigor ($N=5$ Seeds):** Holm--Bonferroni paired $t$-tests confirm `MediumCNN` significantly outperforms `MLP` ($+29.56\text{ pp}$, $p_{\text{Holm}}=3.43\times 10^{-8}$, $d_z=+76.97$), `SmallCNN` ($+29.29\text{ pp}$, $p_{\text{Holm}}=3.43\times 10^{-8}$, $d_z=+80.47$), and `DeepCNN` ($+2.31\text{ pp}$, $p_{\text{Holm}}=1.44\times 10^{-4}$, $d_z=+7.55$).
6. **FP16 AMP & CPU-vs-GPU Green AI Ablations:** Enabling FP16 AMP on `MediumCNN` cuts peak VRAM by $39.3\%$, training NVML energy by $35.4\%$ ($p=0.0040$), and inference energy by $50.1\%$ ($p=0.0032$) with $+0.08\text{ pp}$ accuracy; on `DeepCNN`, AMP cuts VRAM by $40.8\%$ and NVML energy by $31.3\%$ ($p=0.0233$) despite longer runtime ($+39.4\%$). RTX 4050 GPU inference achieves $5.66\times$--$41.58\times$ speedups and $2.46\times$--$16.60\times$ lower CodeCarbon system energy than Intel Core i7-13650HX CPU inference.
