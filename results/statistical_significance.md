# VenoScan Statistical Rigor (1,000-Resample Paired Bootstrap, Blind Test Set)

## 1. 95% Confidence Intervals

| Model                               | Level            | PR-AUC (95% CI)         | ROC-AUC (95% CI)        | Acc% (95% CI)        | Recall% (95% CI)     | Cost/1k (95% CI)        |
| ----------------------------------- | ---------------- | ----------------------- | ----------------------- | -------------------- | -------------------- | ----------------------- |
| Exp 2: ResNet-50 (Baseline)         | Image (n=14,117) | 0.6543 [0.6360, 0.6728] | 0.8676 [0.8599, 0.8753] | 83.23 [82.62, 83.84] | 65.82 [64.04, 67.60] | 523.98 [501.87, 543.60] |
| Exp 3: ConvNeXt-V2-Tiny (Raw)       | Image (n=14,117) | 0.7724 [0.7578, 0.7862] | 0.9200 [0.9147, 0.9253] | 87.66 [87.11, 88.21] | 71.75 [70.20, 73.52] | 402.56 [383.43, 422.90] |
| Exp 4: ConvNeXt-V2-Tiny (YOLO)      | Image (n=14,117) | 0.7860 [0.7728, 0.7990] | 0.9252 [0.9203, 0.9307] | 87.40 [86.87, 87.95] | 74.45 [72.80, 76.18] | 392.93 [373.66, 413.34] |
| Exp 5: ConvNeXt-V2-Tiny (Dual-Head) | Image (n=14,117) | 0.8657 [0.8555, 0.8760] | 0.9553 [0.9517, 0.9589] | 90.12 [89.60, 90.59] | 83.51 [82.19, 84.97] | 288.59 [272.50, 304.24] |
| Exp 6b: ConvNeXt-V2-Base (384+TTA)  | Image (n=14,117) | 0.9315 [0.9247, 0.9385] | 0.9774 [0.9747, 0.9801] | 94.13 [93.74, 94.52] | 88.71 [87.49, 89.97] | 179.57 [166.39, 193.18] |
| Exp 7b: EfficientNetV2-M (384+TTA)  | Image (n=14,117) | 0.9040 [0.8953, 0.9126] | 0.9684 [0.9654, 0.9716] | 92.29 [91.85, 92.71] | 87.55 [86.31, 88.77] | 222.92 [208.47, 236.53] |
| VenoScan (Visual, Image)            | Image (n=14,117) | 0.9351 [0.9285, 0.9419] | 0.9788 [0.9762, 0.9815] | 93.92 [93.52, 94.31] | 90.21 [89.09, 91.40] | 175.67 [162.78, 188.43] |
| VenoScan-Geo (ER, Image)            | Image (n=14,117) | 0.9633 [0.9578, 0.9682] | 0.9891 [0.9874, 0.9906] | 95.63 [95.28, 95.97] | 92.91 [91.93, 93.91] | 126.51 [115.67, 137.71] |
| VenoScan (Visual, Obs)              | Obs (n=7,816)    | 0.9534 [0.9457, 0.9607] | 0.9848 [0.9820, 0.9874] | 94.88 [94.37, 95.34] | 92.42 [91.05, 93.83] | 146.49 [131.26, 161.85] |
| VenoScan-Geo (ER, Obs)              | Obs (n=7,816)    | 0.9773 [0.9728, 0.9814] | 0.9925 [0.9906, 0.9944] | 96.55 [96.11, 96.94] | 94.86 [93.76, 96.01] | 99.03 [85.97, 112.73]   |

## 2. Paired Two-Sided Significance Tests

| Hypothesis                        | Comparison (A vs B)                                                   | Delta PR-AUC | p (PR-AUC) | Delta Cost/1k | p (Cost/1k) |
| --------------------------------- | --------------------------------------------------------------------- | ------------ | ---------- | ------------- | ----------- |
| H1: YOLO Cropping                 | Exp 4: ConvNeXt-V2-Tiny (YOLO) vs Exp 3: ConvNeXt-V2-Tiny (Raw)       | +0.0137      | 0.0040     | -9.63         | 0.1938      |
| H2: Dual-Head + Safe-GeM          | Exp 5: ConvNeXt-V2-Tiny (Dual-Head) vs Exp 4: ConvNeXt-V2-Tiny (YOLO) | +0.0797      | 0.0020     | -104.34       | 0.0020      |
| H3: Hero Backbone vs ResNet-50    | Exp 6b: ConvNeXt-V2-Base (384+TTA) vs Exp 2: ResNet-50 (Baseline)     | +0.2772      | 0.0020     | -344.41       | 0.0020      |
| H4a: Ensemble vs ConvNeXt-Base    | VenoScan (Visual, Image) vs Exp 6b: ConvNeXt-V2-Base (384+TTA)        | +0.0036      | 0.0020     | -3.90         | 0.1858      |
| H4b: Ensemble vs EffNetV2-M       | VenoScan (Visual, Image) vs Exp 7b: EfficientNetV2-M (384+TTA)        | +0.0312      | 0.0020     | -47.25        | 0.0020      |
| H5: Geo Prior (Image Level)       | VenoScan-Geo (ER, Image) vs VenoScan (Visual, Image)                  | +0.0282      | 0.0020     | -49.16        | 0.0020      |
| H6: Geo Prior (Observation Level) | VenoScan-Geo (ER, Obs) vs VenoScan (Visual, Obs)                      | +0.0240      | 0.0020     | -47.47        | 0.0020      |
