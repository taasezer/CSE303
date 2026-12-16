# FP32 vs. FP16 Mixed Precision (AMP) Ablation Summary at n=50000 (5 seeds)

| Model | Metric | FP32 Baseline | FP16 AMP | Delta (AMP vs FP32) | p (paired t) | Cohen's d_z |
| --- | --- | --- | --- | --- | --- | --- |
| MediumCNN | Test Accuracy (%) | 87.24 ± 0.27 | 87.31 ± 0.19 | +0.08 pp | 0.2721 | +0.57 |
| MediumCNN | Macro F1 (%) | 87.23 ± 0.26 | 87.31 ± 0.17 | +0.08 pp | 0.2744 | +0.57 |
| MediumCNN | Train Time (s) | 138.20 ± 8.27 | 95.44 ± 19.59 | -30.9% (1.45x) | 0.0175 | -1.75 |
| MediumCNN | Train Peak VRAM (MB) | 312.4 ± 0.0 | 189.7 ± 0.0 | -39.3% (1.65x) | 0.0000e+00 | const |
| MediumCNN | Train NVML Energy (J) | 7131.1 ± 341.3 | 4607.4 ± 749.6 | -35.4% (1.55x) | 0.0040 | -2.67 |
| MediumCNN | Train CodeCarbon CO2eq (g) | 1.3662 ± 0.0232 | 1.0677 ± 0.1699 | -21.8% (1.28x) | 0.0122 | -1.94 |
| MediumCNN | Infer 1x Time (s) | 1.078 ± 0.053 | 0.673 ± 0.327 | -37.6% (1.60x) | 0.0533 | -1.21 |
| MediumCNN | Infer 1x NVML Energy (J) | 45.29 ± 1.28 | 22.59 ± 7.47 | -50.1% (2.01x) | 0.0032 | -2.83 |
| DeepCNN | Test Accuracy (%) | 84.92 ± 0.36 | 84.57 ± 0.29 | -0.36 pp | 0.0231 | -1.60 |
| DeepCNN | Macro F1 (%) | 84.92 ± 0.37 | 84.56 ± 0.28 | -0.36 pp | 0.0247 | -1.57 |
| DeepCNN | Train Time (s) | 176.34 ± 48.11 | 245.85 ± 29.56 | +39.4% (0.72x) | 0.0783 | +1.05 |
| DeepCNN | Train Peak VRAM (MB) | 350.5 ± 0.0 | 207.4 ± 0.0 | -40.8% (1.69x) | 0.0000e+00 | const |
| DeepCNN | Train NVML Energy (J) | 8818.4 ± 1864.7 | 6055.8 ± 1257.5 | -31.3% (1.46x) | 0.0233 | -1.60 |
| DeepCNN | Train CodeCarbon CO2eq (g) | 1.8485 ± 0.3875 | 1.7361 ± 0.2923 | -6.1% (1.06x) | 0.5453 | -0.30 |
| DeepCNN | Infer 1x Time (s) | 0.831 ± 0.466 | 1.933 ± 0.195 | +132.5% (0.43x) | 0.0054 | +2.46 |
| DeepCNN | Infer 1x NVML Energy (J) | 38.28 ± 15.39 | 36.96 ± 8.07 | -3.4% (1.04x) | 0.8878 | -0.07 |
