# Paired 5-Seed Statistical Significance Tests at n=50000

> Note: Paired differences are computed as `(B - A)` across seeds `[42, 123, 456, 789, 2026]`. Holm-Bonferroni (`p_Holm`) adjusts across the 6 model pairs within each metric. For N=5 paired observations, the minimum achievable two-sided exact Wilcoxon signed-rank p-value is `0.0625`.

| Metric | Comparison (B - A) | Mean Diff | 95% t-CI | p (t-test) | p_Holm | p (Wilcoxon) | Cohen's d_z |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Test Accuracy (%) | SmallCNN - MLP | +0.28 | [+0.08, +0.48] | 0.0187 | 0.0187 | 0.0625 | +1.71 |
| Test Accuracy (%) | MediumCNN - MLP | +29.56 | [+29.09, +30.04] | 6.8363e-09 | 3.4336e-08 | 0.0625 | +76.97 |
| Test Accuracy (%) | DeepCNN - MLP | +27.25 | [+26.58, +27.92] | 3.6422e-08 | 1.0927e-07 | 0.0625 | +50.66 |
| Test Accuracy (%) | MediumCNN - SmallCNN | +29.29 | [+28.84, +29.74] | 5.7227e-09 | 3.4336e-08 | 0.0625 | +80.47 |
| Test Accuracy (%) | DeepCNN - SmallCNN | +26.97 | [+26.36, +27.59] | 2.6588e-08 | 1.0635e-07 | 0.0625 | +54.81 |
| Test Accuracy (%) | DeepCNN - MediumCNN | -2.31 | [-2.69, -1.93] | 7.2081e-05 | 1.4416e-04 | 0.0625 | -7.55 |
| Macro F1 (%) | SmallCNN - MLP | +0.19 | [-0.13, +0.51] | 0.1796 | 0.1796 | 0.1875 | +0.73 |
| Macro F1 (%) | MediumCNN - MLP | +29.79 | [+29.32, +30.26] | 6.2362e-09 | 3.7417e-08 | 0.0625 | +78.76 |
| Macro F1 (%) | DeepCNN - MLP | +27.48 | [+26.83, +28.12] | 3.0186e-08 | 9.0558e-08 | 0.0625 | +53.09 |
| Macro F1 (%) | MediumCNN - SmallCNN | +29.60 | [+29.09, +30.12] | 9.4697e-09 | 4.7349e-08 | 0.0625 | +70.95 |
| Macro F1 (%) | DeepCNN - SmallCNN | +27.29 | [+26.70, +27.87] | 2.1533e-08 | 8.6132e-08 | 0.0625 | +57.77 |
| Macro F1 (%) | DeepCNN - MediumCNN | -2.32 | [-2.67, -1.96] | 5.6134e-05 | 1.1227e-04 | 0.0625 | -8.04 |
| Train Time (s) | SmallCNN - MLP | +3.75 | [-0.33, +7.83] | 0.0634 | 0.1267 | 0.0625 | +1.14 |
| Train Time (s) | MediumCNN - MLP | +118.00 | [+106.23, +129.77] | 9.9019e-06 | 4.9510e-05 | 0.0625 | +12.45 |
| Train Time (s) | DeepCNN - MLP | +156.14 | [+95.65, +216.63] | 0.0020 | 0.0080 | 0.0625 | +3.21 |
| Train Time (s) | MediumCNN - SmallCNN | +114.25 | [+104.10, +124.41] | 6.2647e-06 | 3.7588e-05 | 0.0625 | +13.97 |
| Train Time (s) | DeepCNN - SmallCNN | +152.39 | [+92.81, +211.97] | 0.0021 | 0.0080 | 0.0625 | +3.18 |
| Train Time (s) | DeepCNN - MediumCNN | +38.14 | [-27.15, +103.43] | 0.1801 | 0.1801 | 0.3125 | +0.73 |
| Train NVML Energy (J) | SmallCNN - MLP | +784.9 | [+689.1, +880.7] | 2.2109e-05 | 8.8437e-05 | 0.0625 | +10.17 |
| Train NVML Energy (J) | MediumCNN - MLP | +6816.9 | [+6404.7, +7229.1] | 1.3454e-06 | 8.0722e-06 | 0.0625 | +20.54 |
| Train NVML Energy (J) | DeepCNN - MLP | +8504.3 | [+6207.1, +10801.5] | 5.0526e-04 | 0.0015 | 0.0625 | +4.60 |
| Train NVML Energy (J) | MediumCNN - SmallCNN | +6032.0 | [+5603.9, +6460.1] | 2.5496e-06 | 1.2748e-05 | 0.0625 | +17.50 |
| Train NVML Energy (J) | DeepCNN - SmallCNN | +7719.3 | [+5408.4, +10030.3] | 7.5184e-04 | 0.0015 | 0.0625 | +4.15 |
| Train NVML Energy (J) | DeepCNN - MediumCNN | +1687.3 | [-867.4, +4242.1] | 0.1406 | 0.1406 | 0.3125 | +0.82 |
| Infer 1x Time (s) | SmallCNN - MLP | -0.010 | [-0.025, +0.006] | 0.1677 | 0.3354 | 0.1875 | -0.75 |
| Infer 1x Time (s) | MediumCNN - MLP | +0.864 | [+0.787, +0.940] | 6.1811e-06 | 3.0905e-05 | 0.0625 | +14.01 |
| Infer 1x Time (s) | DeepCNN - MLP | +0.617 | [+0.032, +1.202] | 0.0428 | 0.1714 | 0.0625 | +1.31 |
| Infer 1x Time (s) | MediumCNN - SmallCNN | +0.873 | [+0.800, +0.946] | 4.8921e-06 | 2.9352e-05 | 0.0625 | +14.86 |
| Infer 1x Time (s) | DeepCNN - SmallCNN | +0.627 | [+0.031, +1.222] | 0.0432 | 0.1714 | 0.0625 | +1.31 |
| Infer 1x Time (s) | DeepCNN - MediumCNN | -0.247 | [-0.802, +0.308] | 0.2847 | 0.3354 | 0.6250 | -0.55 |
| Infer 1x NVML Energy (J) | SmallCNN - MLP | +2.85 | [+1.93, +3.76] | 9.9532e-04 | 0.0040 | 0.0625 | +3.86 |
| Infer 1x NVML Energy (J) | MediumCNN - MLP | +42.81 | [+41.02, +44.60] | 3.0795e-07 | 1.5398e-06 | 0.0625 | +29.70 |
| Infer 1x NVML Energy (J) | DeepCNN - MLP | +35.80 | [+16.45, +55.15] | 0.0068 | 0.0204 | 0.0625 | +2.30 |
| Infer 1x NVML Energy (J) | MediumCNN - SmallCNN | +39.97 | [+38.52, +41.42] | 1.7493e-07 | 1.0496e-06 | 0.0625 | +34.21 |
| Infer 1x NVML Energy (J) | DeepCNN - SmallCNN | +32.95 | [+13.50, +52.41] | 0.0093 | 0.0204 | 0.0625 | +2.10 |
| Infer 1x NVML Energy (J) | DeepCNN - MediumCNN | -7.01 | [-26.53, +12.50] | 0.3749 | 0.3749 | 0.6250 | -0.45 |
