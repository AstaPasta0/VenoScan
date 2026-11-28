# VenoScan & VenoScan-Geo

**AI-Powered Snakebite Triage & 1,784-Species Identification — Fast, Explainable, and 100% Local**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20%7C%20MPS%20%7C%20CPU-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-164E42.svg)](LICENSE)
[![Release v1.0.0](https://img.shields.io/badge/Weights-v1.0.0%20(340%20MB%20fp16)-1B365D)](https://github.com/AstaPasta0/VenoScan/releases/tag/v1.0.0)
[![Accuracy](https://img.shields.io/badge/Blind%20Test%20Accuracy-96.55%25-15614C)](#headline-accuracy)
[![Venomous Recall](https://img.shields.io/badge/Venomous%20Recall-94.86%25-B91C1C)](#headline-accuracy)
[![ROC-AUC](https://img.shields.io/badge/ROC--AUC-0.9925-1B365D)](#headline-accuracy)

[Headline Accuracy](#headline-accuracy) · [See It in Action](#see-it-in-action) · [Quick Start](#quick-start) · [How It Works](#how-venoscan-works) · [Dataset](#dataset--validation-protocol) · [Full Benchmarks](#full-benchmarks--statistical-rigor) · [Explainability](#explainable-ai--failure-analysis) · [Architecture Spec](ARCHITECTURE.md) · [Developer Guide](PROJECT_GUIDE.md)

---

Upload a photo of a snake (or 2–6 angles of the same sighting) and **VenoScan** answers three critical questions in under a second—entirely offline on your own computer:

1. **Is it venomous or harmless?** Computes a calibrated clinical risk score optimized for real-world snakebite triage (`5×` penalty for missing a venomous snake vs. `2×` for a false alarm).
2. **What exact species is it?** Ranks the Top-5 matches out of **1,784 global snake species**, complete with common name, taxonomic family, venom profile, geographic range, and Wikipedia / Reptile Database links.
3. **Why did the AI make that call?** Shows a 4-step visual trace—original photo, automatic snake crop, `384×384` network input, and a heatmap highlighting the exact head and scale patterns behind the verdict.

---

## Headline Accuracy

Verified in a **single blind pass** on the official SnakeCLEF 2023 held-out test split (**14,117 unseen photos** representing **7,816 real-world snake sightings** across **1,599 species**). Zero test photos were used for training, tuning, calibration, or threshold selection.

| Mode | Input Type | Accuracy | Venomous Recall *(Catch Rate)* | Harmless Specificity | ROC-AUC | PR-AUC | Exact Species ID *(1,784 Classes: Top-1 / Top-5)* | Clinical Cost / 1k ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **VenoScan** *(Photo Only)* | **Single Photo** (`n = 14,117`) | **93.92%** | **90.21%** | 94.75% | 0.9788 | 0.9351 | 58.53% / 78.95% | 175.67 |
| **VenoScan** *(Photo Only)* | **Multi-Angle Sighting** (`n = 7,816`) | **94.88%** | **92.42%** | 95.48% | 0.9848 | 0.9534 | 64.44% / 84.24% | 146.49 |
| **VenoScan-Geo** *(Photo + Country)* | **Single Photo** (`n = 14,117`) | **95.63%** | **92.91%** | 96.24% | 0.9891 | 0.9633 | 71.59% / 89.93% | 126.51 |
| **VenoScan-Geo** *(Photo + Country)* | **Multi-Angle Sighting** (`n = 7,816`) | **96.55%** | **94.86%** | **96.95%** | **0.9925** | **0.9773** | **76.42% / 92.67%** | **99.03** |

> **Why are "Single Photo" and "Multi-Angle Sighting" different?**
> - **Single Photo (Image Level):** Decisions made from one standalone photo—even if blurry, distant, or partially obscured.
> - **Multi-Angle Sighting (Observation Level):** In real encounters, people often take 2–4 angles of the **same snake** (average `1.80` photos/sighting). Pooling predictions across multiple angles cancels out poor shots and boosts both toxicity triage and exact species ID.
> - **Why does adding Country (`VenoScan-Geo`) help?** Knowing the country (across **209 supported countries**) eliminates lookalike species from other continents (`p = 0.0020`).

---

## See It in Action

Every analysis in the browser workstation or CLI generates a transparent 4-step visual trace and a downloadable 2-row clinical triage report card:

![VenoScan 2-Row Clinical Triage Report Card](results/figures/demo_triage_showcase.png)

- **Step 1 — Original Photograph:** EXIF-corrected field image.
- **Step 2 — YOLO Localization & Crop:** `YOLOv8m-oiv7` detects the snake (dashed amber box), expands a `+15%` safety margin (solid emerald frame) so heads and hoods are never clipped, and removes outer background clutter (`58.0%` average background cut). Heavily camouflaged scenes automatically fall back to the full frame (dashed gray border).
- **Step 3 — `384×384` Network Input:** Exact cropped frame passed into the dual-CNN ensemble.
- **Step 4 — Ensemble LayerCAM Attention:** Sink-free heatmap showing the exact head, hood, and scale features driving the verdict.

---

## Quick Start

VenoScan runs **100% locally** on **Windows**, **macOS (Apple Silicon / Intel)**, and **Linux**—with or without a GPU, and **without** downloading the 15 GB training dataset. It includes **24 bundled blind-test demo specimens** (`demo_samples/`, `1.85 MB`) so you can test venomous and harmless snakes immediately.

On first launch, VenoScan automatically downloads its compact fp16 release weights (**`340.2 MB` total** — `4.0×` smaller than raw training checkpoints) from [GitHub Releases (`v1.0.0`)](https://github.com/AstaPasta0/VenoScan/releases/tag/v1.0.0) into `release/`:
- `venoscan_convnextv2_base_384_fp16.pt` (`176.4 MB`)
- `venoscan_effnetv2_m_384_fp16.pt` (`113.0 MB`)
- `yolov8m-oiv7.pt` (`50.0 MB`)

### Windows (1-Click Setup & Launch)

**Option 1 — Download ZIP (No Git required):**
1. Click the green **`<> Code`** button at the top of this page and select **`Download ZIP`**.
2. Extract the ZIP folder anywhere on your PC (e.g., Desktop or `Documents`).
3. Make sure **Python 3.10+** is installed ([python.org](https://www.python.org/downloads/) — check *"Add python.exe to PATH"* during install).
4. Double-click **`Launch_VenoScan.bat`**.
   - *First run only:* Creates a local `.venv/` inside the folder, automatically installs CUDA 12.8 / 12.4 PyTorch (if an NVIDIA GPU is detected) or lightweight CPU PyTorch, downloads the `~340 MB` release weights, and opens the workstation at `http://127.0.0.1:7860`.
   - *Windows SmartScreen note:* Because the `.bat` came from a downloaded ZIP, Windows may show a one-time blue prompt on the first double-click — click **More info → Run anyway**.
   - *Every run after:* Launches directly in seconds.
5. Click **Sample Venomous** or **Sample Harmless** to test right away, or drop / paste (`Ctrl+V`) any snake photo. Click **Shut Down Server** in the browser when done.

**Option 2 — Git Clone:**
```powershell
git clone [https://github.com/AstaPasta0/VenoScan.git](https://github.com/AstaPasta0/VenoScan.git)
cd VenoScan
.\Launch_VenoScan.bat
```

### macOS (Apple Silicon M1–M4 / Intel)
```bash
git clone [https://github.com/AstaPasta0/VenoScan.git](https://github.com/AstaPasta0/VenoScan.git)
cd VenoScan
python3 -m venv .venv && source .venv/bin/activate
pip install --no-cache-dir torch torchvision
pip install --no-cache-dir -r requirements.txt
python download_weights.py
python app.py
```

### Linux (NVIDIA CUDA / CPU)
```bash
git clone [https://github.com/AstaPasta0/VenoScan.git](https://github.com/AstaPasta0/VenoScan.git)
cd VenoScan
python3 -m venv .venv && source .venv/bin/activate
# For NVIDIA GPU (swap cu128 -> cu124 for older drivers, or omit --index-url for CPU):
pip install --no-cache-dir torch torchvision --index-url [https://download.pytorch.org/whl/cu128](https://download.pytorch.org/whl/cu128)
pip install --no-cache-dir -r requirements.txt
python download_weights.py
python app.py
```

### Command-Line Usage (`predict.py`)
```bash
# Single photo (Visual-Only mode)
python predict.py --images path/to/snake.jpg

# Multi-angle Observation Pooling + Country prior (ISO-2 code) + PNG report card
python predict.py --images angle1.jpg angle2.jpg --country EG --out triage_card.png

# Fast 1-View mode (ideal for CPU laptops) or bypass YOLO crop
python predict.py --images path/to/snake.jpg --no-tta --full-frame

# Instant test on a random blind-test specimen
python predict.py --demo-random
```

### Hardware & Speed Footprint

| Hardware | Backend | Default Mode | Memory Used | Typical Warm Speed |
| :--- | :--- | :--- | :---: | :---: |
| **NVIDIA RTX 5070 (12 GB)** *(verified)* | CUDA (`bf16`) | 4-View TTA + Dual LayerCAM | `~751 MB` VRAM | **`~0.38 s`** (`~0.22 s` Fast) |
| **Any NVIDIA GPU (4 GB+)** | CUDA (`bf16`/`fp16`) | 4-View TTA + Dual LayerCAM | `~1.4 GB` VRAM | `~0.5 – 1.2 s` |
| **Apple Silicon (M1–M4)** | Metal (`MPS`) | 4-View TTA + Dual LayerCAM | `~1.6 GB` RAM | `~1.2 – 2.5 s` |
| **CPU-Only Laptop (8 GB RAM)** | CPU (`fp32`) | Fast 1-View + Stage-3 LayerCAM | `~1.8 GB` RAM | `~2.5 – 4.5 s` |

### Zero-Trace Clean Uninstall
All dependencies (`.venv/`), model weights (`release/`), and library caches (`.cache/` for PyTorch, Ultralytics, `timm`, Hugging Face, and Matplotlib) stay strictly inside the `VenoScan` folder. **Deleting the folder removes 100% of files cleanly with zero remnants on your system drive.**

---

## How VenoScan Works

Standard binary snake classifiers fail in the wild because **"venomous" is not a single visual pattern** (cobras, desert vipers, and coral snakes look completely different), while harmless **Batesian mimics** (milksnakes, watersnakes, hognoses) closely imitate venomous species. VenoScan solves this with an end-to-end **pure-convolutional** pipeline:

![VenoScan & VenoScan-Geo End-to-End Architecture](results/figures/fig13_system_architecture.png)

1. **Object-Localized Cropping (`YOLOv8m-oiv7`):** Isolates snakes from foliage and leaf litter at `512px` RGB (`conf ≥ 0.20`, `+15%` safety margin, `58.0%` average background cut), with automatic full-frame fallback and a non-snake safety check.
2. **Diverse 80/20 Pure-CNN Ensemble (`384×384` + 4-View TTA):** Combines **ConvNeXt-V2-Base** (`80%`, 89M params, FCMAE + IN-22k, `7×7` depthwise kernels + GRN) with **EfficientNetV2-M** (`20%`, 54M params, IN-21k, MBConv / Fused-MBConv).
3. **Dual-Head Multi-Task Learning + `GAP ⊕ Safe-GeM` Pooling:** Both backbones jointly predict **all 1,784 snake species** and **binary toxicity** using concatenated Global Average Pooling and float32-clamped Generalized Mean Pooling (`Safe-GeM`, `p = 3.0`), trained with an asymmetric Focal + cost-sensitive label-smoothing + cross-head consistency loss. This single design leap delivered `+0.0797` PR-AUC and `-104.34` Cost/1k (`p = 0.0020`).
4. **Platt Calibration, Bayes Cutoff & 209-Country Prior:** Dual-head Platt calibration fit strictly on validation reaches **`ECE = 0.0051`**, and the optimal clinical cutoff under `5·FN + 2·FP` converges to **`τ* ≈ 0.285`** (matching exact Bayes Decision Theory `2 / (5 + 2) = 0.2857`). Adding a Dirichlet-smoothed Bayesian country prior (`β = 0.75`) cuts clinical triage cost by another `32%` (`146.49 → 99.03`).

> For every mathematical formula, loss derivation, 3-stage training schedule, and calibration proof, see [**`ARCHITECTURE.md`**](ARCHITECTURE.md).

---

## Dataset & Validation Protocol

Trained and evaluated on **168,262 verified RGB field photos** from the official **SnakeCLEF 2023 (`medium_size`)** benchmark paired with **WHO Medically Important Venomous Snakes (MIVS)** labels (`285` venomous species, `1,499` harmless species).

To prevent multiple photos of the same snake from leaking across splits, `prepare_data.py` groups strictly by **`observation_id`** using `StratifiedGroupKFold(n_splits=7)` and asserts **zero `observation_id` overlap** across Train, Validation, and Blind Test:

| Split | Verified Images | Unique Sightings (`observation_id`) | Unique Species | Harmless (`0`) | Venomous (`1`) | Venomous % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train** | 132,124 | 73,545 | 1,784 | 107,098 | 25,026 | 18.94% |
| **Validation** | 22,021 | 12,254 | 1,529 | 17,850 | 4,171 | 18.94% |
| **Blind Official Test** | 14,117 | 7,816 | 1,599 | 11,522 | 2,595 | 18.38% |
| **Total Verified** | **168,262** | **93,615** | **1,784** | **136,470** | **31,792** | **18.89%** |

![SnakeCLEF 2023 Dataset EDA and Localization Histograms](results/figures/fig7_dataset_eda_histograms.png)

---

## Full Benchmarks & Statistical Rigor

### Controlled 13-Row Ablation Ladder (Blind Official Test Split)

Every row reports a single blind pass using validation-frozen calibration parameters and thresholds (`Cost/1k = 1000 × (5·FN + 2·FP) / N`):

| Model / Experiment | Level | TP | FP | FN | TN | Acc (%) | Prec (%) | Recall (%) | Spec (%) | F1 | PR-AUC | ROC-AUC | ECE ↓ | Cost/1k ↓ | 1,784-Sp Top-1 / Top-5 | τ* |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Exp 1:** Custom 5-Block CNN (Scratch) | Image | 1,249 | 2,095 | 1,346 | 9,427 | 75.63 | 37.35 | 48.13 | 81.82 | 0.4206 | 0.3803 | 0.7325 | 0.0121 | 773.54 | — | 0.280 |
| **Exp 2:** ResNet-50 (Raw, Binary) | Image | 1,708 | 1,481 | 887 | 10,041 | 83.23 | 53.56 | 65.82 | 87.15 | 0.5906 | 0.6543 | 0.8676 | 0.0081 | 523.98 | — | 0.285 |
| **Exp 3:** ConvNeXt-V2-Tiny (Raw, Binary) | Image | 1,862 | 1,009 | 733 | 10,513 | 87.66 | 64.86 | 71.75 | 91.24 | 0.6813 | 0.7724 | 0.9200 | 0.0083 | 402.56 | — | 0.330 |
| **Exp 4:** ConvNeXt-V2-Tiny (YOLO Boxes) | Image | 1,932 | 1,116 | 663 | 10,406 | 87.40 | 63.39 | 74.45 | 90.31 | 0.6847 | 0.7860 | 0.9252 | 0.0101 | 392.93 | — | 0.295 |
| **Exp 5:** ConvNeXt-V2-Tiny (Dual-Head + GeM) | Image | 2,167 | 967 | 428 | 10,555 | 90.12 | 69.14 | 83.51 | 91.61 | 0.7565 | 0.8657 | 0.9553 | 0.0054 | 288.59 | 45.34% / 66.81% | 0.270 |
| **Exp 6a:** ConvNeXt-V2-Base (224px) | Image | 2,252 | 801 | 343 | 10,721 | 91.90 | 73.76 | 86.78 | 93.05 | 0.7975 | 0.8975 | 0.9664 | 0.0055 | 234.96 | 50.83% / 71.60% | 0.255 |
| **Exp 6b:** ConvNeXt-V2-Base (384px + TTA) | Image | 2,302 | 535 | 293 | 10,987 | 94.13 | 81.14 | 88.71 | 95.36 | 0.8476 | 0.9315 | 0.9774 | 0.0056 | 179.57 | 57.12% / 77.80% | 0.295 |
| **Exp 7a:** EfficientNetV2-M (224px) | Image | 2,097 | 997 | 498 | 10,525 | 89.41 | 67.78 | 80.81 | 91.35 | 0.7372 | 0.8333 | 0.9414 | 0.0084 | 317.63 | 41.29% / 62.14% | 0.265 |
| **Exp 7b:** EfficientNetV2-M (384px + TTA) | Image | 2,272 | 766 | 323 | 10,756 | 92.29 | 74.79 | 87.55 | 93.35 | 0.8067 | 0.9040 | 0.9684 | 0.0074 | 222.92 | 50.44% / 71.18% | 0.260 |
| **VenoScan (80/20 Visual Ensemble)** | Image | 2,341 | 605 | 254 | 10,917 | 93.92 | 79.46 | 90.21 | 94.75 | 0.8450 | 0.9351 | 0.9788 | 0.0059 | 175.67 | 58.53% / 78.95% | 0.255 |
| **VenoScan (80/20 Visual Ensemble)** | Observation | 1,402 | 285 | 115 | 6,014 | **94.88** | 83.11 | **92.42** | 95.48 | **0.8752** | **0.9534** | **0.9848** | 0.0135 | **146.49** | **64.44% / 84.24%** | 0.280 |
| **VenoScan-Geo (Ensemble + Country)** | Image | 2,411 | 433 | 184 | 11,089 | 95.63 | 84.77 | 92.91 | 96.24 | 0.8866 | 0.9633 | 0.9891 | **0.0051** | 126.51 | 71.59% / 89.93% | 0.280 |
| **VenoScan-Geo (Ensemble + Country)** | Observation | 1,439 | 192 | **78** | 6,107 | **96.55** | **88.23** | **94.86** | **96.95** | **0.9142** | **0.9773** | **0.9925** | 0.0113 | **99.03** | **76.42% / 92.67%** | 0.290 |

Compared against a standard pretrained ResNet-50 baseline (`Exp 2`), **`VenoScan-Geo`** cuts missed venomous snakes from **34.2% down to 5.1%** (`78` out of `1,517` venomous sightings)—an **81.1% reduction in clinical triage cost** (`523.98 → 99.03`).

![Controlled Ablation Staircase on Blind Test Split](results/figures/fig3_ablation_progression.png)

![Head-to-Head Comparison: Single Backbones vs VenoScan Ensemble](results/figures/fig12_head_to_head_comparison.png)

### Paired Bootstrap Statistical Significance (`B = 1,000` Resamples)

Every architectural milestone was verified via 1,000 paired bootstrap resamples (`bootstrap_stats.py`) on the blind test set (`p = 0.0020` is the exact finite-sample floor `2 / (B + 1)` — **1,000 out of 1,000** resamples favored model A with zero reversals):

| Hypothesis | Comparison (A vs. B) | Δ PR-AUC | Two-Sided *p* | Δ Cost / 1k ↓ | Two-Sided *p* |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **H1:** YOLO Cropping | `Exp 4 (YOLO)` vs. `Exp 3 (Raw)` | `+0.0137` | **`0.0040`** | `-9.63` | `0.1938` |
| **H2:** Dual-Head + Safe-GeM | `Exp 5 (Dual-Head)` vs. `Exp 4 (YOLO)` | **`+0.0797`** | **`0.0020`** | **`-104.34`** | **`0.0020`** |
| **H3:** ConvNeXt-V2-Base 384 vs. Baseline | `Exp 6b` vs. `Exp 2 (ResNet-50)` | **`+0.2772`** | **`0.0020`** | **`-344.41`** | **`0.0020`** |
| **H4a:** Ensemble vs. ConvNeXt-V2-Base | `VenoScan (Visual)` vs. `Exp 6b` | `+0.0036` | **`0.0020`** | `-3.90` | `0.1858` |
| **H4b:** Ensemble vs. EfficientNetV2-M | `VenoScan (Visual)` vs. `Exp 7b` | **`+0.0312`** | **`0.0020`** | **`-47.25`** | **`0.0020`** |
| **H5:** Bayesian Country Prior (Image) | `VenoScan-Geo` vs. `VenoScan` | **`+0.0282`** | **`0.0020`** | **`-49.16`** | **`0.0020`** |
| **H6:** Bayesian Country Prior (Observation) | `VenoScan-Geo (Obs)` vs. `VenoScan (Obs)` | **`+0.0240`** | **`0.0020`** | **`-47.47`** | **`0.0020`** |

- **VenoScan (Visual, Obs) 95% CIs:** Acc `94.88% [94.37, 95.34]` · Recall `92.42% [91.05, 93.83]` · PR-AUC `0.9534 [0.9457, 0.9607]` · ROC-AUC `0.9848 [0.9820, 0.9874]` · Cost/1k `146.49 [131.26, 161.85]`.
- **VenoScan-Geo (ER, Obs) 95% CIs:** Acc `96.55% [96.11, 96.94]` · Recall `94.86% [93.76, 96.01]` · PR-AUC `0.9773 [0.9728, 0.9814]` · ROC-AUC `0.9925 [0.9906, 0.9944]` · Cost/1k `99.03 [85.97, 112.73]`.
- Machine-readable & LaTeX tables: [`results/ablation_table_test.md`](results/ablation_table_test.md) · [`results/statistical_significance.md`](results/statistical_significance.md) · [`results/full_metrics_report.csv`](results/full_metrics_report.csv).

![ROC and Precision-Recall Curves with High-Recall Zoom](results/figures/fig2_roc_pr_curves.png)

![Probability Calibration Reliability Diagram and Clinical Threshold Sweep](results/figures/fig4_calibration_and_threshold.png)

![1,784-Species Top-1 and Top-5 Identification Progression](results/figures/fig6_species_identification.png)

<details>
<summary><b>Expand 4 additional 300-DPI analytical figures (Learning Curves, Confusion Matrices, Risk Histograms & Multi-Metric Dashboard)</b></summary>

#### Validation Learning Curves (`fig1`)
![Training Learning Curves](results/figures/fig1_learning_curves.png)

#### Blind Test Confusion Matrices (`fig5`)
![Confusion Matrices](results/figures/fig5_confusion_matrices.png)

#### Predicted Calibrated Risk-Score Histograms (`fig8`)
![Probability Separation Histograms](results/figures/fig8_probability_histograms.png)

#### Complete Multi-Metric Ablation Dashboard (`fig9`)
![Full Metrics Dashboard](results/figures/fig9_metrics_dashboard.png)

</details>

---

## Explainable AI & Failure Analysis

Standard Stage-4 `Grad-CAM++` on FCMAE-pretrained `ConvNeXt-V2` can occasionally saturate on a single corner border token ("corner-sink" artifact). VenoScan eliminates this by fusing **Stage-3 `ConvNeXt-V2-Base` (`24×24`, weight `0.65`)** with **`EfficientNetV2-M` `bn2` (weight `0.35`)** via **Signed `LayerCAM`** (`+logit` for Venomous evidence, `-logit` for Harmless evidence)—producing clean attention over cranial structures, hoods, and dorsal scale patterning:

![Dual-Backbone LayerCAM Explainability Comparison](results/figures/fig10_gradcam_raw_vs_crop.png)

Inspecting the hardest blind-test mistakes highlights heavily occluded/convergent venomous snakes in False Negatives (*Austrelaps labialis*, *Trimeresurus albolabris*, *Atractaspis bibronii*) and upstream WHO MIVS taxonomic/non-MIVS venomous edge cases (*Craspedocephalus rubeus*, *Micrurus diutius*, *Trimeresurus sabahi*) in nominal False Positives:

![Failure-Mode Analysis Grid Paired with LayerCAM](results/figures/fig11_failure_analysis_grid.png)

---

## Project Structure

```text
VenoScan/
├── Launch_VenoScan.bat          # 1-click self-contained Windows setup & launcher (CUDA 12.8/12.4/CPU)
├── app.py                       # Local clinical triage web workstation (zero external web frameworks)
├── predict.py                   # Standalone inference engine, 4-step visuals, Dual LayerCAM & PNG CLI
├── species_kb.py                # 249 ISO-2 country names + curated species/genus clinical knowledge base
├── config.py                    # Portable paths, zero-trace .cache/ redirect & CUDA/MPS/CPU detection
├── download_weights.py          # Streamed, size-verified release weight fetcher (GitHub Releases v1.0.0)
│
├── prepare_data.py              # Image audit, WHO MIVS mapping & leakage-free StratifiedGroupKFold split
├── detect_boxes.py              # Offline YOLOv8m-oiv7 snake localization across all 168,262 images
├── dataset.py                   # EXIF-safe loader, dynamic crop jitter, hue-safe augs & inverse-sqrt sampler
├── model.py                     # All 5 pure-CNN architectures, SafeGeM pooling & ClinicalDualHeadLoss
├── train.py                     # 3-stage progressive trainer (warmup -> 224 -> 384, LLRD, EMA, bf16)
├── evaluate.py                  # 4-view TTA inference, Platt calibration, τ* sweep, Geo prior & fig1–fig6
├── analytics_charts.py          # Dataset EDA, probability separation, dashboard, head-to-head & fig7–fig13
├── gradcam.py                   # Offline 300-DPI Stage-3 LayerCAM explainability & error grids (fig10–fig11)
├── bootstrap_stats.py           # 1,000-resample paired bootstrap 95% CIs & two-sided p-value tests
├── export_release.py            # Compresses EMA weights to fp16 (4.0× smaller) & builds demo_samples/
│
├── release/                     # Committed metadata (species_map.json, calibration_params.json,
│                                # country_priors.npz [0.47 MB]) + auto-downloaded *.pt weights
├── demo_samples/                # 24 curated single-photo blind-test specimens + manifest.json (1.85 MB)
├── results/                     # All 13 300-DPI figures + showcase card + CSV/Markdown/LaTeX tables
│
├── ARCHITECTURE.md              # Deep mathematical & scientific specification (Methods & Results reference)
├── PROJECT_GUIDE.md             # Developer handbook, full training reproduction, FAQ & roadmap
├── requirements.txt             # Exact Python library dependencies
├── CITATION.cff                 # GitHub native citation metadata
└── LICENSE                      # MIT License
```

---

## Team & Citation

Developed at **Misr University for Science and Technology (MUST)** by:

- **Abdallah Mojibo Qaid**
- **Omar Ashraf Ibrahim**
- **Mahmoud Ahmed Salah**
- **Ahmed Mohammed Matar**
- **Ahmed Ragab Abdellatif**

Built on the official [SnakeCLEF 2023](https://huggingface.co/spaces/BVRA/SnakeCLEF2024) / iNaturalist benchmark, WHO Medically Important Venomous Snakes (MIVS) clinical taxonomy, `timm`, `ultralytics`, `albumentations`, and `pytorch-grad-cam`.

### Citation

*An academic research paper presenting VenoScan and VenoScan-Geo is currently in preparation. This BibTeX entry and [`CITATION.cff`](CITATION.cff) will be updated with full bibliographic details and DOI upon publication.*

```bibtex
@software{venoscan2026,
  title   = {VenoScan and VenoScan-Geo: Multi-Task Pure-CNN Snake Envenomation Triage and 1,784-Species Identification},
  author  = {Abdallah Mojibo Qaid and
             Omar Ashraf Ibrahim and
             Mahmoud Ahmed Salah and
             Ahmed Mohammed Matar and
             Ahmed Ragab Abdellatif},
  year    = {2026},
  version = {1.0.0},
  url     = {[https://github.com/AstaPasta0/VenoScan](https://github.com/AstaPasta0/VenoScan)}
}
```

### License & Clinical Safety Disclaimer

Released under the [**MIT License**](LICENSE).

> **Clinical Safety Disclaimer:** VenoScan and VenoScan-Geo are academic computer-vision decision-support prototypes intended for research, benchmarking, and educational demonstration. They are **not** certified medical devices and must **never** replace emergency clinical evaluation, physician judgment, poison-control consultation, or hospital antivenom protocols. Treat every uncertain snakebite as a medical emergency.