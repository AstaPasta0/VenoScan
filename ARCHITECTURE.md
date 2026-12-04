# VenoScan & VenoScan-Geo — System Architecture & Technical Specification

This document provides the complete engineering, mathematical, and experimental specification of **VenoScan** and **VenoScan-Geo**—from raw benchmark acquisition and integrity auditing through object-localized cropping, biologically safe preprocessing, pure-CNN multi-task modeling, 3-stage progressive training, post-hoc clinical calibration, Bayesian geographic inference, paired bootstrap verification, sink-free explainability, and cross-platform deployment. Every equation, tensor dimension, hyperparameter, and metric below maps directly to the verified source code in this repository.

> **Companion Documentation:** [IEEE Research Methodology Monograph (`METHODOLOGY.md`)](METHODOLOGY.md) · [Quick Start & Benchmarks (`README.md`)](README.md) · [Developer & Reproduction Handbook (`PROJECT_GUIDE.md`)](PROJECT_GUIDE.md)

---

## Table of Contents

1. [Problem Formulation & Pure-CNN Design Philosophy](#1-problem-formulation--pure-cnn-design-philosophy)
2. [End-to-End Training & Inference Dataflow](#2-end-to-end-training--inference-dataflow)
3. [Data Acquisition, Provenance & Zero-Leakage Protocol (`prepare_data.py`)](#3-data-acquisition-provenance--zero-leakage-protocol-prepare_datapy)
4. [Stage-1 Localization: YOLOv8m-oiv7, Train–Serve Parity & Safety Gate (`detect_boxes.py`, `predict.py`)](#4-stage-1-localization-yolov8m-oiv7-trainserve-parity--safety-gate-detect_boxespy-predictpy)
5. [Preprocessing, Biologically Safe Augmentation & Long-Tail Sampling (`dataset.py`)](#5-preprocessing-biologically-safe-augmentation--long-tail-sampling-datasetpy)
6. [Pure-CNN Backbones, Tensor Dimensions & `GAP ⊕ Safe-GeM` Dual-Head Topology (`model.py`)](#6-pure-cnn-backbones-tensor-dimensions--gap--safe-gem-dual-head-topology-modelpy)
7. [Clinical Multi-Task Loss Function (`ClinicalDualHeadLoss`)](#7-clinical-multi-task-loss-function-clinicaldualheadloss)
8. [3-Stage Progressive Training Protocol & Optimization (`train.py`)](#8-3-stage-progressive-training-protocol--optimization-trainpy)
9. [Post-Hoc Ensemble, Platt Calibration, Bayes Cutoff & Bayesian Country Prior (`evaluate.py`)](#9-post-hoc-ensemble-platt-calibration-bayes-cutoff--bayesian-country-prior-evaluatepy)
10. [Controlled Ablation Study & 1,000-Resample Paired Bootstrap Proof (`bootstrap_stats.py`)](#10-controlled-ablation-study--1000-resample-paired-bootstrap-proof-bootstrap_statspy)
11. [Explainable AI: ConvNeXt-V2 Corner-Sink Post-Mortem & Signed Dual-Backbone LayerCAM](#11-explainable-ai-convnext-v2-corner-sink-post-mortem--signed-dual-backbone-layercam)
12. [Forensic Error Analysis & Biological Failure Modes (`gradcam.py`)](#12-forensic-error-analysis--biological-failure-modes-gradcampy)
13. [Clinical Knowledge Base, Weight Compression & Serving Architecture (`species_kb.py`, `export_release.py`, `app.py`)](#13-clinical-knowledge-base-weight-compression--serving-architecture-species_kbpy-export_releasepy-apppy)
14. [Architectural Limitations, Clinical Boundaries & Future Directions](#14-architectural-limitations-clinical-boundaries--future-directions)

---

## 1. Problem Formulation & Pure-CNN Design Philosophy

### Clinical Triage Objective
Given $M \in \{1, \dots, 6\}$ field photographs $\mathcal{I} = \{I_1, \dots, I_M\}$ of a single snake encounter and an optional ISO 3166-1 alpha-2 country code $c \in \mathcal{C} \cup \{\varnothing\}$, VenoScan jointly produces:

1. A **calibrated venomous envenomation risk probability** $\hat{p} \in [0, 1]$ and binary clinical triage verdict $\hat{y} = \mathbb{1}[\hat{p} \ge \tau^*]$, minimizing the asymmetric SnakeCLEF clinical triage cost per 1,000 encounters:

$$
\text{Cost}_{1\text{k}} = \frac{1000}{N}\Big(C_{\text{FN}} \cdot \text{FN} + C_{\text{FP}} \cdot \text{FP}\Big), \qquad C_{\text{FN}} = 5.0, \quad C_{\text{FP}} = 2.0
$$

2. A **posterior species distribution** $\mathbf{p}_{\text{sp}} \in \Delta^{1783}$ over **1,784 global snake species**, returning the Top-5 candidate binomials with taxonomic family, venom profile, observed geographic range, and clinical reference links.
3. A **sink-free spatial attribution map** highlighting the exact cranial, hood, and dorsal scale morphology supporting the predicted verdict.

### Why Pure Convolutional Architectures?
VenoScan intentionally restricts all classification backbones to **pure convolutional neural networks** (`ConvNeXt-V2` and `EfficientNetV2`) rather than Vision Transformers (ViTs):

* **Fine-Grained Morphological Inductive Bias:** Diagnostic snake traits—keeled vs. smooth dorsal scales, loreal heat pits, supraocular shields, vertical pupils, and narrow aposematic ring order—are high-frequency local spatial textures where hierarchical `7×7` depthwise convolutions (`ConvNeXt-V2`) and `MBConv` / `Fused-MBConv` blocks (`EfficientNetV2`) excel without quadratic self-attention overhead.
* **Native Resolution Scaling (`224 → 384`):** Pure convolutional kernels transfer cleanly from `224×224` Stage-2 training to `384×384` Stage-3 high-resolution fine-tuning (`2.94×` more pixels) without interpolating fixed positional embeddings.
* **Clinical Edge Footprint:** The complete standalone fp16 ensemble plus `YOLOv8m-oiv7` localizer occupies **`340.2 MB`** on disk, holds **`~751 MB`** allocated GPU VRAM at runtime, and executes full 4-view TTA + Dual-Backbone LayerCAM in **`~379 ms`** on a single RTX 5070 (or `~2.5–4.5 s` on a CPU-only laptop).

---

## 2. End-to-End Training & Inference Dataflow

![VenoScan & VenoScan-Geo End-to-End Architecture](results/figures/fig13_system_architecture.png)

```text
======================================== OFFLINE TRAINING PIPELINE ========================================
Raw SnakeCLEF 2023 (17 GB Train + 1.5 GB Val 500px archives + 3 official CSVs)
  │
  ├─▶ prepare_data.py     : 16-thread PIL verify (-156 missing, 0 corrupt) + WHO MIVS join
  │                         + StratifiedGroupKFold(n_splits=7) grouped by observation_id (0 leakage)
  │                         ──▶ train.csv (132,124) | val.csv (22,021) | test.csv (14,117) | species_map.json
  │
  ├─▶ detect_boxes.py     : YOLOv8m-oiv7 @ 512px RGB across 168,257 unique JPEGs (14m 51s on RTX 5070)
  │                         ──▶ crop_boxes.csv (13.8 MB; 51.08% detected, 58.0% mean bg clutter removed)
  │
  ├─▶ train.py            : 9 controlled ablation runs (Exp 1 → Exp 7b), bf16, LLRD=0.85, ModelEmaV3,
  │                         early stopping on Validation PR-AUC
  │                         ──▶ checkpoints/<exp>/{best.pt, last.pt, history.csv, manifest.json}
  │
  ├─▶ evaluate.py         : Cached .npz inference (+4-view TTA on 384px members) → Val-only 80/20 fusion,
  │                         Platt calibration, Bayes-aligned τ* sweep, β=0.75 Bayesian country prior
  │                         ──▶ results/{calibration_params.json, ablation_table_test.*, figures/fig1–fig6}
  │
  ├─▶ analytics_charts.py : Dataset EDA, risk separation histograms, dashboard, head-to-head, architecture,
  │   + gradcam.py          4-mode matrix, multi-angle/Platt & regional geo lift + 65/35 Ensemble LayerCAM
  │   + bootstrap_stats.py  (17 PNGs at 300 DPI) + 1,000-resample paired bootstrap 95% CIs & two-sided p-values
  │
  └─▶ export_release.py   : EMA fp32 → fp16 compression (4.0× smaller), 209-country priors npz (0.47 MB),
                            and 24 curated single-photo blind-test demo specimens (1.85 MB)
                            ──▶ release/ (340.2 MB) + demo_samples/ (1.85 MB)

========================================= LIVE CLINICAL SERVING ===========================================
Input: 1..6 EXIF-transposed RGB Photos of ONE Encounter + Optional ISO-2 Country Code c
  │
  ├─▶ Stage 1 (predict.py): PIL.Image RGB → YOLOv8m-oiv7 @ 512px (conf=0.08, iou=0.50)
  │       ├─ Snake/Reptile conf ≥ 0.20 → Crop +15% safety margin → Resize 384×384 RGB
  │       ├─ All photos non-snake ≥ 0.65 (no wildlife hint) → Safety Gate (with 1-click full-frame override)
  │       └─ Else (camouflaged / manual override) → Full frame retained → Resize 384×384 RGB
  │
  ├─▶ Stage 2 (model.py):   4-View TTA (CUDA/MPS) or Fast 1-View (CPU)
  │       ├─ ConvNeXt-V2-Base (w6 = 0.80) → GAP ⊕ Safe-GeM (2,048-d) → (z_bin6, z_sp6 ∈ R^1784)
  │       └─ EfficientNetV2-M (w7 = 0.20) → GAP ⊕ Safe-GeM (2,560-d) → (z_bin7, z_sp7 ∈ R^1784)
  │
  ├─▶ Stage 3 (predict.py): Logit fusion → Optional +0.75·log P(c|s) → p_agg → Platt calibrator
  │                         → Probability-mean across M angles (risk) & Logit-mean across M angles (species)
  │
  ├─▶ Stage 4 (predict.py): Clinical verdict (p_final ≥ τ*) → Signed Dual-Backbone LayerCAM
  │                         (0.65 ConvNeXt-V2 Stage-3 24×24 + 0.35 EffNetV2-M bn2; fast Stage-3 on CPU)
  │
  └─▶ Stage 5 (app.py):     Local clinical workstation + species_kb.py profiles + thread-safe 2-row PNG card
```

---

## 3. Data Acquisition, Provenance & Zero-Leakage Protocol (`prepare_data.py`)

### Official Benchmark Provenance
To ensure peer-reviewed scientific reproducibility rather than relying on small unverified scrapes, VenoScan is built directly on the official **SnakeCLEF 2023 (`medium_size`, 500px)** iNaturalist field photography benchmark paired with the official **WHO Medically Important Venomous Snakes (MIVS)** status taxonomy:

| Raw Source File (`data/raw/`) | Size | Records / Contents | Role in Pipeline |
| :--- | :---: | :--- | :--- |
| `SnakeCLEF2023-train-medium_size.tar.gz` | ~17.0 GB | 500px iNaturalist field JPEGs | Training + Validation image pool |
| `SnakeCLEF2023-val-medium_size.tar.gz` | ~1.5 GB | 500px official SnakeCLEF evaluation JPEGs | Strictly held-out Blind Test images |
| `SnakeCLEF2023-TrainMetadata-iNat.csv` | ~15.0 MB | `154,301` raw image records (`observation_id`, `class_id`, `binomial_name`, `code`, `image_path`) | Primary train/val metadata |
| `SnakeCLEF2023-ValMetadata.csv` | ~1.4 MB | `14,117` official evaluation records | Strictly held-out Blind Test metadata |
| `venomous_status_list.csv` | ~15 KB | `1,784` species (`class_id`, `MIVS` ∈ `{0, 1}`) | Official WHO binary toxicity mapping (`285` venomous, `1,499` harmless) |

*(The optional 5.1 GB HerpMapper archive `SnakeCLEF2023-TrainMetadata-HM.csv` was deliberately excluded so all training, validation, and blind-test records maintain uniform iNaturalist provenance.)*

### Multi-Threaded Integrity Audit & Zero-Leakage Grouping
`prepare_data.py` executes four deterministic checks before writing processed CSVs:

1. **WHO MIVS Target Join:** Maps every `class_id` to its official binary toxicity flag (`MIVS = 1` venomous, `0` harmless), confirming `100%` coverage across all `1,784` taxa (`285` venomous = `15.98%` of species; `1,499` harmless = `84.02%` of species).
2. **16-Thread Disk & JPEG Integrity Verification:** Checks file existence, non-zero byte size, and `PIL.Image.verify()` (~2,700 images/sec; `57 s` train pool, `5 s` official test):
   * **Train pool:** `154,301` raw rows $\to$ **`154,145` verified RGB images** (`156` missing files removed; **`0` corrupt JPEGs**).
   * **Official blind test:** `14,117` raw rows $\to$ **`14,117` verified RGB images** (`0` missing; `0` corrupt).
   * **Unique path audit:** The `168,262` verified rows reference `168,257` unique file paths (`5` duplicate metadata entries strictly within-split; `0` cross-split path collisions).
3. **Strict `observation_id` Grouping:** Field sightings average **`1.80` photographs per encounter** sharing an `observation_id`. Splitting randomly by image would leak near-identical views of the same snake across splits. `prepare_data.py` removes any `observation_id` present in the official blind test (`0` overlaps found), then partitions the `154,145`-image pool via **`StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42)`** grouped by `observation_id` and stratified by `venomous`, enforcing:

$$
\mathcal{O}_{\text{train}} \cap \mathcal{O}_{\text{val}} = \emptyset, \qquad
\mathcal{O}_{\text{train}} \cap \mathcal{O}_{\text{test}} = \emptyset, \qquad
\mathcal{O}_{\text{val}} \cap \mathcal{O}_{\text{test}} = \emptyset
$$

4. **Contiguous Species Index (`species_map.json`):** Maps the `1,784` training `class_id` values strictly from the training split to contiguous indices `0..1783` (assigning `-100` to any unseen species in val/test for PyTorch `ignore_index` safety; verified **`0` unseen species images** in both Validation and Blind Test) and stores the aligned `venomous_mask`.

| Split | Source | Verified Images | Unique Sightings (`observation_id`) | Unique Species | Harmless (`0`) | Venomous (`1`) | Venomous Rate | Unseen Species |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train** | iNat Pool (`6/7`) | 132,124 | 73,545 | 1,784 | 107,098 | 25,026 | 18.94% | 0 |
| **Validation** | iNat Pool (`1/7`) | 22,021 | 12,254 | 1,529 | 17,850 | 4,171 | 18.94% | 0 |
| **Blind Test** | Official SnakeCLEF Val | 14,117 | 7,816 | 1,599 | 11,522 | 2,595 | 18.38% | 0 |
| **Total** | **Verified Corpus** | **168,262** | **93,615** | **1,784** | **136,470** | **31,792** | **18.89%** | **0** |

* **Dual Class Imbalance:** The benchmark combines a **4.29 : 1** binary imbalance (`81.11%` harmless vs. `18.89%` venomous—where a trivial all-harmless classifier scores `81.1%` accuracy at a catastrophic `947.1` clinical cost/1k) with a severe power-law long tail across `1,784` species (mean `87.8` images/venomous species vs. `71.4` images/harmless species, with rare tropical taxa having only a handful of examples). Validation and Blind Test preserve natural clinical prevalence untouched.
* **Upstream Synonym Integrity Note:** SnakeCLEF 2023's official `venomous_status_list.csv` contains a known upstream WHO synonym edge case (e.g., *Macrovipera lebetinus* marked `0` due to WHO spelling *M. lebetina*). Official `train.csv`, `val.csv`, and `test.csv` are kept strictly unmodified for benchmark parity; `export_release.py` automatically filters upstream label contradictions when curating the 24-specimen `demo_samples/` showcase pack.

![SnakeCLEF 2023 Dataset EDA and Localization Histograms](results/figures/fig7_dataset_eda_histograms.png)

---

## 4. Stage-1 Localization: YOLOv8m-oiv7, Train–Serve Parity & Safety Gate (`detect_boxes.py`, `predict.py`)

Wild snake photographs frequently place the animal across `<30%` of the frame surrounded by leaf litter, grass, rocks, and soil.

### Offline Dataset Localization (`detect_boxes.py`)
Rather than duplicating ~15 GB of cropped JPEGs on disk, `detect_boxes.py` executes **`YOLOv8m-oiv7`** (pretrained on Google Open Images V7, which natively includes `Snake` and `Reptile` classes) across all `168,257` unique EXIF-transposed RGB `PIL.Image` files at `imgsz=512` (batch size `64`, 8 worker threads, resume-safe CSV flushing every `2,048` images):

* **Total Runtime (RTX 5070):** `14m 51s` (`188.65 images/sec`).
* **Coordinate Cache:** `data/processed/crop_boxes.csv` (**`13.8 MB`**), caching candidate detections down to `YOLO_SAVE_CONF = 0.10`.
* **Active Operating Threshold (`YOLO_USE_CONF = 0.20`):**
  * **Snake detections:** `85,953` images (**`51.08%`**)
  * **Reptile fallbacks:** `0` images (`0.00%`)
  * **Full-image safe fallbacks:** `82,304` images (**`48.92%`**) — preserving full context when camouflaged snakes score `< 0.20` prevents cropping background rocks or foliage.
  * **Mean background removed (on detected boxes):** **`58.0%`** of image area discarded prior to CNN resizing.

### In-RAM Safety-Margin Cropping & Dynamic Jitter
Given detected coordinates $(x_1, y_1, x_2, y_2)$ with $w_b = x_2 - x_1$ and $h_b = y_2 - y_1$ (requiring $w_b, h_b \ge 16$ px), the crop expands symmetrically by margin $m$:

$$
x_1' = \max\!\big(0,\, \lfloor x_1 - m \cdot w_b \rceil\big), \quad
y_1' = \max\!\big(0,\, \lfloor y_1 - m \cdot h_b \rceil\big)
$$

$$
x_2' = \min\!\big(W,\, \lfloor x_2 + m \cdot w_b \rceil\big), \quad
y_2' = \min\!\big(H,\, \lfloor y_2 + m \cdot h_b \rceil\big)
$$

* **Training (`dataset.py`):** $m \sim \mathcal{U}(0.05, 0.25)$ randomized every epoch so the classifiers generalize across loose and tight crops.
* **Evaluation & Live Serving (`dataset.py`, `predict.py`):** Fixed $m = 0.15$ (`+15%` safety margin) so snouts, cobra hoods, and tail tips are never clipped.

### Critical Train–Serve Parity & Live Non-Snake Safety Gate (`predict.py`)
* **RGB Channel Parity:** Ultralytics treats raw NumPy arrays as OpenCV `BGR` (swapping Red and Blue channels) while treating `PIL.Image` objects as `RGB`. `predict.py` explicitly converts inputs via `Image.fromarray(img_np)` at `imgsz=512`, preserving **100% channel and resolution parity** with `detect_boxes.py`.
* **3-Tier Live Decision Logic:**
  1. **Snake / Reptile Detection:** Highest-confidence `Snake` (priority 1) or `Reptile` (priority 2) box with `conf ≥ 0.20` $\to$ crop with `+15%` margin (`status = "detected"`).
  2. **Non-Snake Safety Gate:** If **zero** wildlife/reptile hints (`snake`, `reptile`, `lizard`, `worm`, `caterpillar`, `crocodile`, `alligator`, `tortoise`, `turtle`, `animal`) appear at `conf ≥ 0.08` **and** a non-snake object (vehicle, person, mammal, furniture, electronics, food, etc.) is detected at `conf ≥ 0.65`, that photo is flagged `non_snake_warning`. In multi-photo encounters, the sighting is rejected **only if all uploaded photos** trigger `non_snake_warning` (`all(...)`)—preventing false rejection if even one angle contains a snake—and always offers a 1-click **Force full-frame** override.
  3. **Camouflage Fallback:** Otherwise retains the full frame (`status = "fallback"`).
* **4-State Unambiguous Visual Encoding (`draw_localization_visual`):**
  * `detected`: Background outside crop dimmed to `34%` brightness, thick high-contrast **dashed amber** raw YOLO box, **solid emerald** `+15%` crop frame.
  * `fallback`: Full frame framed by a **dashed slate-gray** border (distinct from amber to prevent legend ambiguity).
  * `manual_full_frame`: Full frame framed by a **solid blue** border (`YOLO skipped`).
  * `non_snake_warning`: Non-snake box framed in **solid crimson** with `38%` dimmed surround.

---

## 5. Preprocessing, Biologically Safe Augmentation & Long-Tail Sampling (`dataset.py`)

1. **EXIF Orientation Normalization:** Mobile photos store rotation in EXIF metadata rather than pixel layout. `ImageOps.exif_transpose(img).convert("RGB")` is enforced uniformly across `detect_boxes.py`, `dataset.py`, `gradcam.py`, `predict.py`, and `app.py` so images and bounding boxes remain strictly aligned.
2. **Biologically Safe Augmentation Policy (`albumentations`):**
   * **Stage-2 Standard Training (`224×224`):** `RandomResizedCrop(224, scale=(0.75, 1.0), ratio=(0.85, 1.15), p=1.0)` $\to$ `HorizontalFlip(p=0.5)` $\to$ `Rotate(±25°, BORDER_REFLECT_101, p=0.5)` $\to$ `RandomBrightnessContrast(±0.15, p=0.5)` $\to$ `MotionBlur(3–5 px, p=0.15)` $\to$ `CoarseDropout(1–6 holes, 5–15% H/W, p=0.30)`.
   * **Stage-3 High-Res Polish (`384×384`, `light_aug=True`):** `RandomResizedCrop(384, scale=(0.85, 1.0), ratio=(0.9, 1.1), p=1.0)` $\to$ `HorizontalFlip(p=0.5)` $\to$ `Rotate(±15°, BORDER_REFLECT_101, p=0.4)` $\to$ `RandomBrightnessContrast(±0.10, p=0.4)`. Disabling blur and heavy dropout lets final weights converge on fine cranial scales and micro-patterns.
   * **Evaluation & Live Serving:** Deterministic `A.Resize(img_size, img_size)` $\to$ per-backbone `A.Normalize(mean, std)` $\to$ `ToTensorV2()`.
   * **Biologically Forbidden Augmentations:** **Hue shifts and cross-class MixUp are strictly disabled.** Aposematic banding color order (e.g., red-on-yellow venomous *Micrurus* coral snakes vs. red-on-black harmless *Lampropeltis* milksnakes) is taxonomically diagnostic; shifting hue or blending species invalidates biological labels.
3. **Per-Backbone Channel Standardization:** Resolved dynamically via `timm.data.resolve_model_data_config()` and saved inside every checkpoint:
   * `CustomScratchCNN`, `ResNet-50`, `ConvNeXt-V2-Tiny`, `ConvNeXt-V2-Base`: `mean=(0.485, 0.456, 0.406)`, `std=(0.229, 0.224, 0.225)`.
   * `EfficientNetV2-M` (`tf_efficientnetv2_m.in21k_ft_in1k`): `mean=(0.5, 0.5, 0.5)`, `std=(0.5, 0.5, 0.5)`.
4. **Capped Inverse-Square-Root Long-Tail Sampler (Exp 5–7):** Draws `132,124` training samples per epoch with replacement using capped species weight:

$$
w_s = \min\!\left(\frac{1}{\sqrt{N_s}},\; 20.0 \cdot \min_{j \in \{1..1784\}} \frac{1}{\sqrt{N_j}}\right)
$$

   This raises rare venomous taxa into every epoch while the `20×` cap prevents memorizing singleton classes.
5. **Multi-Worker Stability (`worker_init_fn`):** Locks `cv2.setNumThreads(0)` and `cv2.ocl.setUseOpenCL(False)` with deterministic per-worker seeding (`SEED + worker_id`) to prevent OpenCV thread deadlocks under Windows `spawn` multiprocessing.

---

## 6. Pure-CNN Backbones, Tensor Dimensions & `GAP ⊕ Safe-GeM` Dual-Head Topology (`model.py`)

### All 5 Pure-CNN Architectures Evaluated

| Exp(s) | Architecture (`timm` ID) | Params | Drop Path | Native Feature Map (`384px` / `224px`) | Pooled Dim | Dual-Head | Pretraining |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Exp 1 | `CustomScratchCNN` (`5× [Conv3×3-BN-SiLU]×2 + MaxPool`, `3→32→64→128→256→512`) | ~4.7M | 0.0 | `512 × 7 × 7` *(224px)* | 512 | No | Random Init |
| Exp 2 | `resnet50.a1_in1k` | 25.6M | 0.0 | `2048 × 7 × 7` *(224px)* | 2,048 | No | ImageNet-1k (A1) |
| Exp 3–4 | `convnextv2_tiny.fcmae_ft_in22k_in1k_384` | 28.6M | 0.2 | `768 × 7 × 7` *(224px)* | 768 | No | FCMAE + IN-22k → 1k |
| Exp 5 | `convnextv2_tiny.fcmae_ft_in22k_in1k_384` | 28.6M | 0.2 | `768 × 7 × 7` *(224px)* | 1,536 | **Yes** | FCMAE + IN-22k → 1k |
| **Exp 6a–6b** | **`convnextv2_base.fcmae_ft_in22k_in1k_384`** *(Hero 80%)* | **88.7M** | **0.2** | **`1024 × 12 × 12`** *(384px)* / `1024 × 7 × 7` | **2,048** | **Yes** | **FCMAE + IN-22k → 1k** |
| **Exp 7a–7b** | **`tf_efficientnetv2_m.in21k_ft_in1k`** *(Partner 20%)* | **54.1M** | **0.2** | **`1280 × 12 × 12`** *(384px)* / `1280 × 7 × 7` | **2,560** | **Yes** | **ImageNet-21k → 1k** |

### Production Ensemble Tensor Shape Trace (`384×384` Input)

| Pipeline Stage | Branch A (`ConvNeXt-V2-Base`, `80%`) | Branch B (`EfficientNetV2-M`, `20%`) |
| :--- | :--- | :--- |
| Input Crop (after 4-View TTA per view) | `(1, 3, 384, 384)` | `(1, 3, 384, 384)` |
| Intermediate LayerCAM Target Feature Map | Stage 3 (`stages[-2].blocks[-1]`): **`(1, 512, 24, 24)`** | Final Conv-BN (`bn2`): **`(1, 1280, 12, 12)`** |
| Final Backbone Feature Map (`forward_features`) | Stage 4: `(1, 1024, 12, 12)` | Stage 7: `(1, 1280, 12, 12)` |
| `GAP ⊕ Safe-GeM` + `LayerNorm` Embedding $\mathbf{h}$ | `(1, 2048)` | `(1, 2560)` |
| Binary Toxicity Head (`Linear → SiLU → Drop(0.3) → Linear`) | `2048 → 512 → 1` ($z_{\text{bin}}^{(6)} \in \mathbb{R}$) | `2560 → 512 → 1` ($z_{\text{bin}}^{(7)} \in \mathbb{R}$) |
| 1,784-Species Head (`Drop(0.2) → Linear`) | `2048 → 1784` ($\mathbf{z}_{\text{sp}}^{(6)} \in \mathbb{R}^{1784}$) | `2560 → 1784` ($\mathbf{z}_{\text{sp}}^{(7)} \in \mathbb{R}^{1784}$) |

### `GAP ⊕ Safe-GeM` Spatial Pooling
Global Average Pooling (GAP) averages every spatial token equally, diluting a small diagnostic viper head inside a coiled body. Generalized Mean (GeM) pooling acts as a learnable spatial spotlight ($p = 1 \to \text{GAP}$, $p \to \infty \to \text{MaxPool}$). Because `ConvNeXt-V2` emits negative feature values after GELU and Global Response Normalization (GRN)—which cause `NaN` gradients under fractional powers $x^p$—**`SafeGeM`** executes in guarded float32 precision (`_disable_cuda_amp`):

$$
\mathbf{g}_{\text{GeM}}(\mathbf{F}) = \left( \frac{1}{H' W'} \sum_{u=1}^{H'} \sum_{v=1}^{W'} \max\!\big(\epsilon,\, \text{ReLU}(\mathbf{F}_{:,u,v})\big)^{\,p} \right)^{\!1/p}, \qquad p = \text{clip}(p_{\text{learn}},\, 1.0,\, 6.0),\quad p_0 = 3.0,\quad \epsilon = 10^{-6}
$$

Concatenating GAP and Safe-GeM preserves both global body/coloration cues and peak local cranial/scale features:

$$
\mathbf{h} = \text{LayerNorm}\!\Big(\big[\,\mathbf{g}_{\text{GAP}}(\mathbf{F}) \;\|\; \mathbf{g}_{\text{GeM}}(\mathbf{F})\,\big]\Big) \in \mathbb{R}^{2C}
$$

![Dual-Head Pure-CNN Topology, GAP + Safe-GeM and ClinicalDualHeadLoss Signal Flow](results/figures/meth_fig2_dual_head_topology_and_loss.png)

---

## 7. Clinical Multi-Task Loss Function (`ClinicalDualHeadLoss`)

Single-head baselines (Exp 1–4) optimize `StandardBinaryLoss` (unweighted float32 `BCEWithLogitsLoss`). Dual-head models (Exp 5–7) optimize **`ClinicalDualHeadLoss`** inside forced **`float32`** precision (`_disable_cuda_amp`) to prevent `bfloat16` underflow in focal powers and log-softmax probabilities:

$$
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{bin}} + \lambda_{\text{sp}}\,\mathcal{L}_{\text{sp}} + \lambda_{\text{cons}}\,\mathcal{L}_{\text{cons}}, \qquad \lambda_{\text{sp}} = 0.6,\quad \lambda_{\text{cons}} = 0.2
$$

### 7.1 Asymmetric Clinical Focal Binary Loss ($\mathcal{L}_{\text{bin}}$)
Embeds the `5:2` clinical cost asymmetry via positive weight $\alpha_+ = C_{\text{FN}} / C_{\text{FP}} = 2.5$ and focal exponent $\gamma = 2.0$:

$$
\mathcal{L}_{\text{bin}}(z_{\text{bin}}, y) = w(y)\,(1 - p_t)^{\gamma}\,\text{BCEWithLogits}(z_{\text{bin}}, y), \qquad
p_t = \exp\!\big(-\text{BCEWithLogits}(z_{\text{bin}}, y)\big), \qquad
w(y) = \begin{cases} 2.5 & y = 1 \\ 1.0 & y = 0 \end{cases}
$$

### 7.2 Cost-Sensitive Label-Smoothed Species Cross-Entropy ($\mathcal{L}_{\text{sp}}$)
Uniform label smoothing ($\varepsilon = 0.10$) across 1,784 species would assign `~84%` of smoothing mass onto harmless species even when the ground-truth snake is deadly—teaching the species head to bleed probability mass into harmless classes. Derived from the SnakeCLEF clinical penalty matrix via affinity $A(y, k) = 1 - L(y, k)/5$, `ClinicalDualHeadLoss` enforces **zero smoothing leakage from venomous ground truth onto harmless taxa**:

$$
A(y, k) = \begin{cases}
0.6 \cdot \mathbb{1}[k \in \mathcal{V}] & \text{if } y \in \mathcal{V} \quad (\text{exact } 0.0 \text{ on all } 1,499 \text{ harmless classes}) \\
0.8 \cdot \mathbb{1}[k \notin \mathcal{V}] + 0.6 \cdot \mathbb{1}[k \in \mathcal{V}] & \text{if } y \notin \mathcal{V}
\end{cases}
$$

Setting $A(y, y) = 0$ and normalizing $\hat{A}(y, k) = A(y, k) / \sum_{j \neq y} A(y, j)$ yields soft target $\tilde{q}_k = (1 - \varepsilon)\mathbb{1}[k = y] + \varepsilon \hat{A}(y, k)$ ($\varepsilon = 0.10$) and:

$$
\mathcal{L}_{\text{sp}} = -\sum_{k=1}^{1784} \tilde{q}_k \log \text{softmax}(\mathbf{z}_{\text{sp}})_k
$$

### 7.3 Cross-Head Probability Consistency Loss ($\mathcal{L}_{\text{cons}}$)
Computes the aggregate venomous probability implied by the 1,784-species softmax, $p_{\text{agg}} = \text{clip}\!\left(\sum_{k \in \mathcal{V}} \text{softmax}(\mathbf{z}_{\text{sp}})_k,\, 10^{-6},\, 1 - 10^{-6}\right)$, and aligns the binary toxicity logit to stop-gradient $\text{sg}(p_{\text{agg}})$ so fine-grained taxonomic knowledge reinforces binary triage without distorting species gradients:

$$
\mathcal{L}_{\text{cons}} = \text{BCEWithLogits}\!\big(z_{\text{bin}},\, \text{sg}(p_{\text{agg}})\big)
$$

---

## 8. 3-Stage Progressive Training Protocol & Optimization (`train.py`)

All 9 training stages ran on a single **NVIDIA GeForce RTX 5070 (12 GB VRAM, Blackwell `sm_120`, native `bfloat16`)** with `torch.set_float32_matmul_precision("high")`, `AdamW` (`weight_decay = 1e-2`, zero decay on biases, 1D parameters, LayerNorm/BatchNorm, and GRN layers), cosine LR decay with `5%` linear warmup to `0.01 × lr_max`, gradient norm clipping (`max_norm = 1.0`), `ModelEmaV3(decay=0.9992, use_warmup=True, warmup_power=0.75)`, and checkpoint selection strictly by peak **Validation PR-AUC** (`EARLY_STOP_PATIENCE = 5`).

### 3-Stage Curriculum & Layer-Wise LR Decay (`LLRD = 0.85`)
1. **Stage 1 — Frozen-Backbone Head Warmup (`1–2` epochs):** Freezes `model.backbone` in `.eval()` mode (`backbone_lr = 0.0`) so randomly initialized 1,784-species heads align cleanly before unfreezing pretrained ImageNet-22k filters; resets EMA weights (`ema.set(model)`) immediately after warmup.
2. **Stage 2 — Full `224×224` Fine-Tuning (`12–16` epochs):** Unfreezes all parameters with **Layer-Wise LR Decay (`0.85`)**:
   * `ConvNeXt-V2`: `stages.3 / norm_pre` $\times 1.0$, `stages.2` $\times 0.85$, `stages.1` $\times 0.85^2$, `stem / stages.0` $\times 0.85^3$.
   * `EfficientNetV2-M`: `blocks.5–6 / conv_head / bn2` $\times 1.0$, `blocks.3–4` $\times 0.85$, `blocks.2` $\times 0.85^2$, `conv_stem / bn1 / blocks.0–1` $\times 0.85^3$.
   * `ResNet-50`: `layer4` $\times 1.0$, `layer3` $\times 0.85$, `layer2` $\times 0.85^2$, `conv1 / bn1 / layer1` $\times 0.85^3$.
3. **Stage 3 — `384×384` High-Resolution Polish (`4` epochs):** Initializes from Stage-2 `best.pt` EMA weights (`init_from`), enables gradient checkpointing (`grad_ckpt = True`) to fit inside 12 GB VRAM (`~10.2–10.5 GB` peak), switches to gentle learning rates and `light_aug = True`, and adapts kernels to sharper cranial/scale resolution.

![Three-Stage Progressive Training Curriculum and 4-Mode Clinical Serving Flow](results/figures/meth_fig3_training_and_4mode_inference.png)

### Complete 9-Run Hyperparameter, Compute & Train/Validation Loss Schedule

| Run ID | Resolution | Eff. Batch (`bs × accum`) | Warmup + Max Ep | Backbone LR / Head LR | Best Ep (`best.pt`) | Best Train / Val Loss | Final Ep Train / Val Loss | Observed Time / Ep |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp1_custom_cnn` | `224×224` | 64 (`64×1`) | 0 + 15 | `1.0e-3` / `1.0e-3` | Ep 15 | `0.4231` / `0.4352` | Ep 15: `0.4231` / `0.4352` | ~230 s |
| `exp2_resnet50` | `224×224` | 64 (`64×1`) | 1 + 12 | `1.0e-4` / `1.0e-3` | Ep 9 | `0.2209` / `0.3723` | Ep 12: `0.2079` / `0.3830` | ~254 s |
| `exp3_convnextv2_tiny_raw` | `224×224` | 64 (`64×1`) | 1 + 12 | `5.0e-5` / `5.0e-4` | Ep 8 | `0.1534` / `0.3210` | Ep 12: `0.1211` / `0.3695` | ~530 s |
| `exp4_convnextv2_tiny_crop` | `224×224` | 64 (`64×1`) | 1 + 12 | `5.0e-5` / `5.0e-4` | Ep 11 | `0.1177` / `0.3698` | Ep 12: `0.1153` / `0.3744` | ~526 s |
| `exp5_convnextv2_tiny_dual` | `224×224` | 64 (`64×1`) | 2 + 16 | `5.0e-5` / `3.0e-4` | Ep 16 | `1.0958` / `2.3909` | Ep 16: `1.0958` / `2.3909` | ~518 s |
| `exp6_convnextv2_base_224` | `224×224` | 64 (`32×2`) | 2 + 16 *(early stop Ep 12)* | `4.0e-5` / `3.0e-4` | Ep 7 | `1.0317` / `2.1484` | Ep 12: `0.8700` / `2.2054` | ~1,213 s |
| **`exp6_convnextv2_base_384`** | **`384×384`** | 64 (`8×8`, Grad Ckpt + Light Aug) | 0 + 4 | `1.0e-5` / `5.0e-5` | **Ep 2** | **`0.9075` / `1.9271`** | Ep 4: `0.8731` / `1.9478` | ~3,935 s |
| `exp7_effnetv2_m_224` | `224×224` | 64 (`32×2`) | 2 + 16 | `6.0e-5` / `3.0e-4` | Ep 15 | `0.9434` / `2.6807` | Ep 16: `0.9435` / `2.6798` | ~585 s |
| **`exp7_effnetv2_m_384`** | **`384×384`** | 72 (`12×6`, Grad Ckpt + Light Aug) | 0 + 4 | `1.5e-5` / `6.0e-5` | **Ep 1** | **`1.1531` / `2.2405`** | Ep 4: `0.9802` / `2.3533` | ~2,699 s |

### Data-Grounded Loss & Convergence Analysis (`fig1_learning_curves.png`)
* **Two Native Loss Scales (`BCE` vs. `ClinicalDualHeadLoss`):** Single-head runs (`Exp 1–4`, Panel A) optimize unweighted binary cross-entropy (`~0.11–0.52`), whereas dual-head runs (`Exp 5–7`, Panel B) optimize the 3-term multi-task objective $\mathcal{L}_{\text{bin}} + 0.6\mathcal{L}_{\text{sp}} + 0.2\mathcal{L}_{\text{cons}}$ over `1,784` classes (`~0.87–3.03`). Keeping them on separate native-scale panels preserves visual fidelity.
* **Why Single-Head Validation BCE Rises Slightly After Epoch 4 While PR-AUC Keeps Climbing (`Exp 2–4`):** In `Exp 2`, `Exp 3`, and `Exp 4`, raw validation BCE reaches its minimum at Epoch 4 (`0.3485`, `0.2772`, and `0.2764`, respectively) before edging up to `0.3723`, `0.3210`, and `0.3698` at the peak-PR-AUC epochs (`Ep 9`, `Ep 8`, `Ep 11`). This reflects standard logit sharpening on ambiguous boundary images: rank ordering (`PR-AUC` / `ROC-AUC`) improves even as raw logit magnitude becomes overconfident—an effect later neutralized by validation Platt temperature scaling ($a \in [0.390, 0.538] < 1.0$).
* **Why Dual-Head Validation Loss Sits Above Training Loss (`Exp 5–7`):** Dual-head training (`use_sampler = True`) draws inverse-$\sqrt{N_s}$-rebalanced batches so rare species are practiced more evenly, whereas validation evaluates on the natural heavy-tailed iNaturalist distribution alongside $\varepsilon = 0.10$ cost-sensitive label smoothing across `1,784` classes (which induces a positive entropy floor on $\mathcal{L}_{\text{sp}}$). Crucially, transitioning from `224×224` to `384×384` Stage-3 polish sharply lowers validation loss (`2.1484 → 1.9271` in `ConvNeXt-V2-Base`; `2.6807 → 2.2405` in `EfficientNetV2-M`), confirming genuine fine-grained morphological generalization rather than memorization.
* **Stage-3 High-Res Adaptation Speed:** `exp6_convnextv2_base_384` peaked at **Epoch 2** (`Val PR-AUC = 0.9257`, `Val SpTop1 = 57.89%`, up from `0.8925` / `51.42%` at 224px) and `exp7_effnetv2_m_384` peaked at **Epoch 1** (`Val PR-AUC = 0.8882`, `Val SpTop1 = 50.64%`, up from `0.8361` / `41.57%` at 224px) before validation loss gently rose (`1.9138 → 1.9478` and `2.2405 → 2.3533`)—confirming that PR-AUC-guided `best.pt` selection locked in the exact generalization peak.
* **Uncalibrated Imbalance Trap (`Exp 1`):** Under unweighted BCE and a naive `0.50` cutoff, `Exp 1` stayed conservatively below `0.50` (`Val Recall = 7.9%` at Ep 15 despite `ROC-AUC = 0.7266`), directly motivating asymmetric clinical loss and post-hoc threshold calibration.

![Validation Learning Curves Across All Pure-CNN Experiments](results/figures/fig1_learning_curves.png)

---

## 9. Post-Hoc Ensemble, Platt Calibration, Bayes Cutoff & Bayesian Country Prior (`evaluate.py`)

Every post-hoc coefficient saved in `release/calibration_params.json` was fit **strictly on the Validation split (`n = 22,021` images / `12,254` sightings)** and frozen prior to the single blind Test pass.

### 9.1 4-View GPU Test-Time Augmentation (TTA)
Both `384×384` ensemble members average binary and 1,784-species logits across 4 deterministic views: (1) original `384×384` crop, (2) horizontal flip, (3) 90% central zoom (`5%` border trim bilinearly interpolated back to `384×384`), and (4) 90% central zoom + horizontal flip.

### 9.2 80/20 Dual-Backbone Logit Fusion
Grid-searching $w \in [0.50, 0.90]$ (`17` steps) on Validation PR-AUC selected **$w_6 = 0.80$ (`ConvNeXt-V2-Base`)** and **$w_7 = 0.20$ (`EfficientNetV2-M`)**:

$$
z_{\text{bin}}^{\text{ens}} = 0.80\,z_{\text{bin}}^{(6)} + 0.20\,z_{\text{bin}}^{(7)}, \qquad
\mathbf{z}_{\text{sp}}^{\text{ens}} = 0.80\,\mathbf{z}_{\text{sp}}^{(6)} + 0.20\,\mathbf{z}_{\text{sp}}^{(7)}
$$

### 9.3 Dirichlet-Smoothed Bayesian Country Prior (`VenoScan-Geo`)
Built strictly from `train.csv` across **`209` valid ISO 3166-1 alpha-2 countries** (after case-insensitively filtering `"UNKNOWN"`, `"NAN"`, `"NONE"`, `""`) with Dirichlet smoothing $\alpha = 2.0$:

$$
P(c \mid s) = \frac{N_{s, c} + \alpha\,P(c)}{N_s + \alpha}, \qquad
P(c) = \frac{\sum_{s'} N_{s', c}}{\sum_{s', c'} N_{s', c'}}
$$

Sweeping prior strength $\beta \in \{0.0, 0.25, 0.50, 0.75, 1.0, 1.25, 1.5\}$ on Validation PR-AUC selected **$\beta = 0.75$**:

$$
\mathbf{z}_{\text{sp}}^{\text{geo}}(c) = \mathbf{z}_{\text{sp}}^{\text{ens}} + 0.75 \log P(c \mid \cdot)
$$

Countries absent from training priors automatically default to zero log-prior (`Visual-Only` fallback with an explicit user warning).

### 9.4 Single-Head & Dual-Head Platt Calibration + Exact Bayes Cutoff Proof
* **Single-Head Baselines (Exp 1–4):** 2-parameter Platt scaling $\hat{p}_{\text{cal}} = \sigma(a \cdot z_{\text{bin}} + b)$ fit via `L-BFGS-B` on Validation NLL with bounds $a \in [0.05, 10.0]$, $b \in [-6.0, 6.0]$.
* **Dual-Head Models & Ensemble (Exp 5–7, `VenoScan`, `VenoScan-Geo`):** 3-parameter dual-head logistic calibrator fusing binary logit $z_{\text{bin}}$ with the logit of species-head aggregated toxicity $p_{\text{agg}} = \sum_{k \in \mathcal{V}} \text{softmax}(\mathbf{z}_{\text{sp}})_k$ (clipped to $[10^{-6}, 1 - 10^{-6}]$) via `L-BFGS-B` with bounds $w_{\text{bin}}, w_{\text{agg}} \in [0.0, 10.0]$, $b \in [-6.0, 6.0]$:

$$
\hat{p}_{\text{cal}} = \sigma\!\Big(w_{\text{bin}}\,z_{\text{bin}}^{\text{ens}} + w_{\text{agg}}\,\text{logit}(p_{\text{agg}}) + b\Big)
$$

Evaluating calibration via 15-bin Expected Calibration Error (ECE) and Brier score on the blind test set reduces uncalibrated visual fusion ECE (`0.0289`) by **`5.67×`** down to **`ECE = 0.0059`** (**Mode 1: VenoScan Base**) and **`ECE = 0.0051`** (**Mode 3: VenoScan-Geo**), while cutting Brier score by **`83.1%`** across the benchmark (`0.1341` in `Exp 1` $\to$ **`0.0226`** in **Mode 4: VenoScan-Geo + Multi-Angle**):

| Model / Deployment Mode | Calibration Form | $a$ or $w_{\text{bin}}$ | $w_{\text{agg}}$ | Intercept $b$ | Reliance Ratio ($w_{\text{agg}} / w_{\text{bin}}$) | Frozen $\tau^*$ | Blind Test ECE ↓ | Blind Test Brier ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Exp 1`: Custom 5-Block CNN | Single-Head | `0.8751` | — | `-0.2219` | — | `0.280` | `0.0121` | `0.1341` |
| `Exp 2`: ResNet-50 (Baseline) | Single-Head | `0.5378` | — | `-0.4786` | — | `0.285` | `0.0081` | `0.0995` |
| `Exp 3`: ConvNeXt-V2-Tiny (Raw) | Single-Head | `0.4874` | — | `-0.3470` | — | `0.330` | `0.0083` | `0.0790` |
| `Exp 4`: ConvNeXt-V2-Tiny (YOLO) | Single-Head | `0.3901` | — | `-0.3849` | — | `0.295` | `0.0101` | `0.0765` |
| `Exp 5`: ConvNeXt-V2-Tiny (`224`, Dual) | Dual-Head | `0.2872` | `0.7739` | `-0.2623` | **`2.69×`** | `0.270` | `0.0054` | `0.0592` |
| `Exp 6a`: ConvNeXt-V2-Base (`224`) | Dual-Head | `0.2629` | `0.8125` | `-0.2950` | **`3.09×`** | `0.255` | `0.0055` | `0.0500` |
| `Exp 7a`: EfficientNetV2-M (`224`) | Dual-Head | `0.2091` | `0.8141` | `-0.3819` | `3.89×` | `0.265` | `0.0084` | `0.0655` |
| `Exp 6b`: ConvNeXt-V2-Base (`384+TTA`) | Dual-Head | `0.2112` | `0.9791` | `-0.2165` | **`4.64×`** | `0.295` | `0.0056` | `0.0394` |
| `Exp 7b`: EfficientNetV2-M (`384+TTA`) | Dual-Head | `0.1905` | `1.0093` | `-0.4446` | `5.30×` | `0.260` | `0.0074` | `0.0484` |
| **Mode 1: VenoScan Base** *(Single-Photo, Visual)* | Dual-Head | `0.1589` | `1.0954` | `-0.2619` | **`6.89×`** | `0.255` | `0.0059` | `0.0382` |
| **Mode 2: VenoScan + Multi-Angle** *(Visual)* | Dual-Head + Pool | `0.1589` | `1.0954` | `-0.2619` | **`6.89×`** | `0.280` | `0.0135` | `0.0335` |
| **Mode 3: VenoScan-Geo** *(Single-Photo + Country)* | Dual-Head + Prior | `0.0584` | `1.0978` | `-0.3298` | **`18.79×`** | `0.280` | **`0.0051`** | `0.0273` |
| **Mode 4: VenoScan-Geo + Multi-Angle** *(Full ER)* | Dual-Head + Prior + Pool | `0.0584` | `1.0978` | `-0.3298` | **`18.79×`** | `0.290` | `0.0113` | **`0.0226`** |

Notice the emergent **Taxonomic Reliance Shift (`2.69× → 3.09× → 4.64× → 6.89× → 18.79×`)**: as spatial resolution, ensemble diversity, and geographic conditioning strengthen the 1,784-species posterior, `L-BFGS-B` on validation NLL automatically shifts calibration weight toward $\text{logit}(p_{\text{agg}})$ while retaining $w_{\text{bin}}$ as a visual safety anchor when exact species certainty is low.

Under exact **Bayes Decision Theory** with $C_{\text{FN}} = 5.0$ and $C_{\text{FP}} = 2.0$, a perfectly calibrated model minimizes expected clinical cost by flagging `VENOMOUS` whenever:

$$
C_{\text{FN}} \cdot p \ge C_{\text{FP}} \cdot (1 - p) \iff p \ge \tau_{\text{Bayes}} = \frac{C_{\text{FP}}}{C_{\text{FN}} + C_{\text{FP}}} = \frac{2}{5 + 2} \approx \mathbf{0.2857}
$$

Independently sweeping $\tau \in [0.05, 0.95]$ (`181` grid points) strictly on Validation converges to **`τ* = 0.255`** (Mode 1), **`0.280`** (Mode 2 & Mode 3), and **`0.290`** (Mode 4)—tightly bracketing $\tau_{\text{Bayes}} = 0.2857$ and independently verifying probability calibration.

### 9.5 Multi-Angle Observation Pooling (Probability-Space vs. Logit-Space)
For encounters with $M \ge 2$ photos sharing an `observation_id`, VenoScan intentionally pools each head in its optimal mathematical space:

$$
\hat{p}_{\text{obs}} = \frac{1}{M}\sum_{m=1}^{M} \hat{p}_{\text{cal}}^{(m)} \quad (\text{calibrated probability space}), \qquad
\mathbf{z}_{\text{sp}}^{\text{obs}} = \frac{1}{M}\sum_{m=1}^{M} \mathbf{z}_{\text{sp}}^{(m)} \quad (\text{species logit space})
$$

* **Why probability space for risk:** Averaging bounded calibrated probabilities prevents a single blurry or occluded extreme logit from overwhelming $M - 1$ clear angles.
* **Why logit space for 1,784-species ID:** Averaging log-odds computes the geometric mean of unnormalized class likelihoods, sharply amplifying species consistently supported across multiple views while adding the constant country log-prior once per sighting.
* **Separate Observation Cutoff ($\tau_{\text{obs}}^*$):** Swept independently on Validation observation-level predictions (`12,254` sightings) to account for lower score variance after pooling.

![Probability Calibration Reliability Diagram and Clinical Threshold Sweep](results/figures/fig4_calibration_and_threshold.png)

![Inside VenoScan: Multi-Angle Observation Scaling and Dual-Head Platt Mechanism](results/figures/fig15_multi_angle_and_platt_mechanism.png)

![Predicted Calibrated Risk-Score Separation Histograms](results/figures/fig8_probability_histograms.png)

---

## 10. Controlled Ablation Study & 1,000-Resample Paired Bootstrap Proof (`bootstrap_stats.py`)

### 10.1 Full Official Blind Test Benchmark (`n = 14,117` Single-Photo Images / `7,816` Multi-Angle Sightings)

| Model / Deployment Mode | Level (`N`) | TP | FP | FN | TN | Acc (%) | Prec (%) | Recall (%) | Spec (%) | F1 | PR-AUC | ROC-AUC | ECE ↓ | Brier ↓ | Cost/1k ↓ | 1,784-Sp Top-1 / Top-5 | τ* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Exp 1: Custom 5-Block CNN (Scratch) | Single-Photo (`14,117`) | 1,249 | 2,095 | 1,346 | 9,427 | 75.63 | 37.35 | 48.13 | 81.82 | 0.4206 | 0.3803 | 0.7325 | 0.0121 | 0.1341 | 773.54 | — | 0.280 |
| Exp 2: ResNet-50 (Raw, Binary) | Single-Photo (`14,117`) | 1,708 | 1,481 | 887 | 10,041 | 83.23 | 53.56 | 65.82 | 87.15 | 0.5906 | 0.6543 | 0.8676 | 0.0081 | 0.0995 | 523.98 | — | 0.285 |
| Exp 3: ConvNeXt-V2-Tiny (Raw, Binary) | Single-Photo (`14,117`) | 1,862 | 1,009 | 733 | 10,513 | 87.66 | 64.86 | 71.75 | 91.24 | 0.6813 | 0.7724 | 0.9200 | 0.0083 | 0.0790 | 402.56 | — | 0.330 |
| Exp 4: ConvNeXt-V2-Tiny (YOLO Boxes) | Single-Photo (`14,117`) | 1,932 | 1,116 | 663 | 10,406 | 87.40 | 63.39 | 74.45 | 90.31 | 0.6847 | 0.7860 | 0.9252 | 0.0101 | 0.0765 | 392.93 | — | 0.295 |
| Exp 5: ConvNeXt-V2-Tiny (Dual-Head + GeM) | Single-Photo (`14,117`) | 2,167 | 967 | 428 | 10,555 | 90.12 | 69.14 | 83.51 | 91.61 | 0.7565 | 0.8657 | 0.9553 | 0.0054 | 0.0592 | 288.59 | 45.34% / 66.81% | 0.270 |
| Exp 6a: ConvNeXt-V2-Base (224px) | Single-Photo (`14,117`) | 2,252 | 801 | 343 | 10,721 | 91.90 | 73.76 | 86.78 | 93.05 | 0.7975 | 0.8975 | 0.9664 | 0.0055 | 0.0500 | 234.96 | 50.83% / 71.60% | 0.255 |
| Exp 6b: ConvNeXt-V2-Base (384px + TTA) | Single-Photo (`14,117`) | 2,302 | 535 | 293 | 10,987 | 94.13 | 81.14 | 88.71 | 95.36 | 0.8476 | 0.9315 | 0.9774 | 0.0056 | 0.0394 | 179.57 | 57.12% / 77.80% | 0.295 |
| Exp 7a: EfficientNetV2-M (224px) | Single-Photo (`14,117`) | 2,097 | 997 | 498 | 10,525 | 89.41 | 67.78 | 80.81 | 91.35 | 0.7372 | 0.8333 | 0.9414 | 0.0084 | 0.0655 | 317.63 | 41.29% / 62.14% | 0.265 |
| Exp 7b: EfficientNetV2-M (384px + TTA) | Single-Photo (`14,117`) | 2,272 | 766 | 323 | 10,756 | 92.29 | 74.79 | 87.55 | 93.35 | 0.8067 | 0.9040 | 0.9684 | 0.0074 | 0.0484 | 222.92 | 50.44% / 71.18% | 0.260 |
| **Mode 1: VenoScan Base (Single-Photo, Visual)** | Single-Photo (`14,117`) | 2,341 | 605 | 254 | 10,917 | 93.92 | 79.46 | 90.21 | 94.75 | 0.8450 | 0.9351 | 0.9788 | 0.0059 | 0.0382 | 175.67 | 58.53% / 78.95% | 0.255 |
| **Mode 2: VenoScan + Multi-Angle (Visual)** | Multi-Angle (`7,816`) | 1,402 | 285 | 115 | 6,014 | **94.88** | 83.11 | **92.42** | 95.48 | **0.8752** | **0.9534** | **0.9848** | 0.0135 | 0.0335 | **146.49** | **64.44% / 84.24%** | 0.280 |
| **Mode 3: VenoScan-Geo (Single-Photo + Country)** | Single-Photo (`14,117`) | 2,411 | 433 | 184 | 11,089 | 95.63 | 84.77 | 92.91 | 96.24 | 0.8866 | 0.9633 | 0.9891 | **0.0051** | 0.0273 | 126.51 | 71.59% / 89.93% | 0.280 |
| **Mode 4: VenoScan-Geo + Multi-Angle (Full ER)** | Multi-Angle (`7,816`) | 1,439 | 192 | **78** | 6,107 | **96.55** | **88.23** | **94.86** | **96.95** | **0.9142** | **0.9773** | **0.9925** | 0.0113 | **0.0226** | **99.03** | **76.42% / 92.67%** | 0.290 |

![VenoScan 4-Mode Clinical Deployment Matrix](results/figures/fig14_venoscan_4mode_matrix.png)

### 10.2 Paired Bootstrap 95% Confidence Intervals & Two-Sided $p$-Values ($B = 1,000$)

Using paired index resampling ($B = 1,000$, `seed = 42`) so both models are scored on identical bootstrap draws, the two-sided $p$-value is computed as $p = \min\!\big(1,\, 2 \cdot \min(\frac{\#\{\Delta \le 0\} + 1}{B + 1},\, \frac{\#\{\Delta \ge 0\} + 1}{B + 1})\big)$ (exact finite-sample floor `0.0020` when **1,000/1,000** resamples agree):

| Model / Deployment Mode | Level | PR-AUC (95% CI) | ROC-AUC (95% CI) | Acc % (95% CI) | Recall % (95% CI) | Cost / 1k (95% CI) ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Exp 2: ResNet-50 (Baseline) | Single-Photo (`14,117`) | `0.6543 [0.6360, 0.6728]` | `0.8676 [0.8599, 0.8753]` | `83.23 [82.62, 83.84]` | `65.82 [64.04, 67.60]` | `523.98 [501.87, 543.60]` |
| Exp 3: ConvNeXt-V2-Tiny (Raw) | Single-Photo (`14,117`) | `0.7724 [0.7578, 0.7862]` | `0.9200 [0.9147, 0.9253]` | `87.66 [87.11, 88.21]` | `71.75 [70.20, 73.52]` | `402.56 [383.43, 422.90]` |
| Exp 4: ConvNeXt-V2-Tiny (YOLO) | Single-Photo (`14,117`) | `0.7860 [0.7728, 0.7990]` | `0.9252 [0.9203, 0.9307]` | `87.40 [86.87, 87.95]` | `74.45 [72.80, 76.18]` | `392.93 [373.66, 413.34]` |
| Exp 5: ConvNeXt-V2-Tiny (Dual-Head) | Single-Photo (`14,117`) | `0.8657 [0.8555, 0.8760]` | `0.9553 [0.9517, 0.9589]` | `90.12 [89.60, 90.59]` | `83.51 [82.19, 84.97]` | `288.59 [272.50, 304.24]` |
| Exp 6b: ConvNeXt-V2-Base (384+TTA) | Single-Photo (`14,117`) | `0.9315 [0.9247, 0.9385]` | `0.9774 [0.9747, 0.9801]` | `94.13 [93.74, 94.52]` | `88.71 [87.49, 89.97]` | `179.57 [166.39, 193.18]` |
| Exp 7b: EfficientNetV2-M (384+TTA) | Single-Photo (`14,117`) | `0.9040 [0.8953, 0.9126]` | `0.9684 [0.9654, 0.9716]` | `92.29 [91.85, 92.71]` | `87.55 [86.31, 88.77]` | `222.92 [208.47, 236.53]` |
| **Mode 1: VenoScan Base (Single-Photo, Visual)** | Single-Photo (`14,117`) | `0.9351 [0.9285, 0.9419]` | `0.9788 [0.9762, 0.9815]` | `93.92 [93.52, 94.31]` | `90.21 [89.09, 91.40]` | `175.67 [162.78, 188.43]` |
| **Mode 2: VenoScan + Multi-Angle (Visual)** | Multi-Angle (`7,816`) | `0.9534 [0.9457, 0.9607]` | `0.9848 [0.9820, 0.9874]` | `94.88 [94.37, 95.34]` | `92.42 [91.05, 93.83]` | `146.49 [131.26, 161.85]` |
| **Mode 3: VenoScan-Geo (Single-Photo + Country)** | Single-Photo (`14,117`) | `0.9633 [0.9578, 0.9682]` | `0.9891 [0.9874, 0.9906]` | `95.63 [95.28, 95.97]` | `92.91 [91.93, 93.91]` | `126.51 [115.67, 137.71]` |
| **Mode 4: VenoScan-Geo + Multi-Angle (Full ER)** | Multi-Angle (`7,816`) | **`0.9773 [0.9728, 0.9814]`** | **`0.9925 [0.9906, 0.9944]`** | **`96.55 [96.11, 96.94]`** | **`94.86 [93.76, 96.01]`** | **`99.03 [85.97, 112.73]`** |

| Hypothesis | Comparison (A vs. B) | Δ PR-AUC | Two-Sided *p* (PR-AUC) | Δ Cost / 1k ↓ | Two-Sided *p* (Cost) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **H1:** YOLO Localization | `Exp 4 (YOLO)` vs. `Exp 3 (Raw)` | `+0.0137` | **`0.0040`** | `-9.63` | `0.1938` |
| **H2:** Dual-Head + Safe-GeM | `Exp 5 (Dual-Head)` vs. `Exp 4 (YOLO)` | **`+0.0797`** | **`0.0020`** | **`-104.34`** | **`0.0020`** |
| **H3:** Hero Backbone vs. Baseline | `Exp 6b` vs. `Exp 2 (ResNet-50)` | **`+0.2772`** | **`0.0020`** | **`-344.41`** | **`0.0020`** |
| **H4a:** 80/20 Ensemble vs. ConvNeXt-Base | `Mode 1 (VenoScan Base)` vs. `Exp 6b` | `+0.0036` | **`0.0020`** | `-3.90` | `0.1858` |
| **H4b:** 80/20 Ensemble vs. EffNetV2-M | `Mode 1 (VenoScan Base)` vs. `Exp 7b` | **`+0.0312`** | **`0.0020`** | **`-47.25`** | **`0.0020`** |
| **H5:** Bayesian Country Prior (Single-Photo) | `Mode 3 (VenoScan-Geo)` vs. `Mode 1 (Base)` | **`+0.0282`** | **`0.0020`** | **`-49.16`** | **`0.0020`** |
| **H6:** Bayesian Country Prior (Multi-Angle) | `Mode 4 (Geo + Multi-Angle)` vs. `Mode 2 (+ Multi-Angle)` | **`+0.0240`** | **`0.0020`** | **`-47.47`** | **`0.0020`** |

![Statistical Rigor Bootstrap Forest Plot and Regional Geolocation Lift](results/figures/fig16_bootstrap_and_regional_geo_lift.png)

![ROC and Precision-Recall Curves with High-Recall Zoom](results/figures/fig2_roc_pr_curves.png)

![Controlled Ablation Staircase on Blind Test Split](results/figures/fig3_ablation_progression.png)

![Blind Test Confusion Matrices](results/figures/fig5_confusion_matrices.png)

![1,784-Species Top-1 and Top-5 Identification Progression](results/figures/fig6_species_identification.png)

![Complete Multi-Metric Ablation Dashboard](results/figures/fig9_metrics_dashboard.png)

![Head-to-Head Comparison: Single Backbones vs VenoScan Ensemble](results/figures/fig12_head_to_head_comparison.png)

---

## 11. Explainable AI: ConvNeXt-V2 Corner-Sink Post-Mortem & Signed Dual-Backbone LayerCAM

### Root-Cause Post-Mortem of Stage-4 `Grad-CAM++`
During live clinical stress testing of `ConvNeXt-V2-Base`, running standard `Grad-CAM++` on Stage 4 (`stages[-1].blocks[-1]`, `12×12` grid) occasionally yielded a saturated bright-red dot in an empty top-right corner while the snake appeared dark purple—even when `ConvNeXt-V2-Base` (`99.6%`), `EfficientNetV2-M` (`99.9%`), and the 1,784-species head (`100.0%`) all independently agreed on the exact venomous viper. Two interacting effects caused this artifact:

1. **Stage-4 Register / Corner-Sink Tokens:** FCMAE-pretrained `ConvNeXt-V2` combines zero-padded `7×7` depthwise convolutions with Global Response Normalization (GRN), occasionally parking high-norm global background summaries in a single border token at the `12×12` terminal stage.
2. **Higher-Order Gradient Amplification:** `Grad-CAM++` raises spatial gradients to 2nd and 3rd powers directly beneath `SafeGeM(p = 3.0)`. Dividing the raw heatmap by that single corner outlier compressed true snake activations down to `~0.05`.

### Engineered Solution: Signed Dual-Backbone `LayerCAM` (`predict.py`, `gradcam.py`)
1. **Sink-Free Spatial Layer Selection:** Targets **`ConvNeXt-V2-Base` Stage 3 (`stages[-2].blocks[-1]`, `24×24` grid — `4×` higher spatial resolution, free of Stage-4 corner sinks)** combined with **`EfficientNetV2-M` `bn2` (`12×12`)**.
2. **First-Order Element-Wise Weighting (`LayerCAM`):** Replaces cubed `Grad-CAM++` coefficients with positive element-wise gradient–activation products, preventing single-pixel outlier saturation.
3. **Signed Verdict Targeting (`SignedLogitTarget`):** Backpropagates $s \cdot z_{\text{bin}}$ where $s = +1$ for `VENOMOUS` verdicts and $s = -1$ for `HARMLESS` verdicts—ensuring harmless decisions explain anatomical evidence of safety rather than searching for absent venom cues.
4. **Ensemble Blending & Zero-Leak Hook Hygiene:** Fuses maps via $M_{\text{ens}} = \text{norm}(0.65\,M_{\text{CNX2-S3}} + 0.35\,M_{\text{EffV2-bn2}})$ on GPU/MPS (or fast Stage-3 `ConvNeXt-V2` `LayerCAM` on CPU-only laptops), guards flat heatmaps with `np.nan_to_num`, and releases every forward/backward hook inside a `finally` block (`0` lingering hooks verified).

![Dual-Backbone LayerCAM Explainability Comparison](results/figures/fig10_gradcam_raw_vs_crop.png)

---

## 12. Forensic Error Analysis & Biological Failure Modes (`gradcam.py`)

Auditing the hardest blind-test mistakes (`78` missed venomous sightings out of `1,517` and `192` false alarms out of `6,299` in **Mode 4: VenoScan-Geo + Multi-Angle**) using verdict-signed `65/35` Ensemble `LayerCAM` demonstrates biologically structured edge cases rather than arbitrary noise:

* **Hardest False Negatives (Missed Venomous Snakes):** Concentrated in habitat-occluded or low-contrast field frames (*Austrelaps labialis* partially hidden in ground litter, *Trimeresurus albolabris* in small/shadow clutter) and morphological convergence (*Atractaspis bibronii*, a fossorial stiletto snake whose cylindrical head closely resembles harmless burrowing *Lycophidion* wolf snakes).
* **Nominal `MIVS = 0` Specimens Flagged as Venomous (Taxonomic, Non-MIVS & Batesian Mimics):** The highest-confidence "false positives" in **Mode 1** include upstream WHO taxonomic synonyms (*Craspedocephalus rubeus*, matched to its WHO MIVS synonym *Trimeresurus rubeus*), biologically venomous non-MIVS species (*Micrurus diutius* coral snake and *Trimeresurus sabahi* pit viper), and classic Batesian mimics (*Lampropeltis* milksnakes, *Nerodia* watersnakes, *Heterodon* hognoses). Under the `5:2` clinical cost function, escalating genuine biological venom apparatus and high-fidelity mimics for hospital monitoring is safety-aligned behavior.
* **Geographic Disambiguation (`Mode 1 → Mode 3` & `Mode 2 → Mode 4`):** Conditioning on country priors (`β = 0.75`) suppresses out-of-range lookalikes (for example, dropping *Micrurus diutius* in Trinidad & Tobago from `0.995` to `0.111`), simultaneously cutting Multi-Angle False Negatives (`115 → 78`, `-32.2%`) and False Positives (`285 → 192`, `-32.6%`).

![Failure-Mode Analysis Grid Paired with LayerCAM](results/figures/fig11_failure_analysis_grid.png)

---

## 13. Clinical Knowledge Base, Weight Compression & Serving Architecture (`species_kb.py`, `export_release.py`, `app.py`)

### 3-Tier Herpetological Knowledge Base & Dynamic Range Inference (`species_kb.py`, `predict.py`)
Every predicted species from `0..1783` is enriched with clinical context via a deterministic 3-tier fallback cascade:
1. **Exact Species Match (`SPECIES_DB` — 82 high-impact venomous & iconic harmless species):** Supplies exact common name, family, venom profile, and clinical/natural-history note.
2. **Genus Taxonomy Fallback (`GENUS_DB` — 110+ global genera across `Elapidae`, `Viperidae`, `Colubridae`, `Atractaspididae`, `Psammophiidae`, `Lamprophiidae`, `Pythonidae`, `Boidae`, `Typhlopidae`):** Supplies genus group name, family, and venom profile aligned strictly to the WHO `is_venomous` mask.
3. **WHO MIVS Universal Fallback:** Guarantees clean, non-empty clinical text for every remaining tail taxon across all `1,784` classes, plus direct Wikipedia and Reptile Database links.
* **Dynamic Geographic Range Inference:** Observed country ranges shown in the UI and PNG report card are computed dynamically from `country_priors.npz` (`_species_top_countries`: Top-5 countries where $\exp(\log P(c \mid s)) \ge 0.06$, mapped to full names via all `249` entries in `ISO_COUNTRIES`).

### 4.0× Release Weight Compression (`export_release.py`)
Stripping optimizer/raw model states and storing floating-point EMA weights in **`float16`** (upcast cleanly to `float32` / `bfloat16` on load) compresses the standalone bundle by `3.5×` with zero degradation (verified **24/24 [100.0%]** toxicity accuracy and **20/24 [83.3%]** exact 1,784-species Top-1 on `demo_samples/`):

| Release Artifact (`release/` & `demo_samples/`) | Raw Checkpoint | Release Artifact | Reduction |
| :--- | :---: | :---: | :---: |
| `venoscan_convnextv2_base_384_fp16.pt` | 705.2 MB | **176.4 MB** | **4.0× smaller** |
| `venoscan_effnetv2_m_384_fp16.pt` | 451.1 MB | **113.0 MB** | **4.0× smaller** |
| `yolov8m-oiv7.pt` | 50.0 MB | **50.0 MB** | Native |
| `country_priors.npz` (209 ISO-2 countries, `fp16` compressed) | — | **0.47 MB** | Standalone |
| `species_map.json` + `calibration_params.json` | — | **0.33 MB** | Standalone |
| `demo_samples/` (24 single-photo blind-test JPEGs + manifest) | — | **1.85 MB** | Portable demo |
| **Total Standalone Release Bundle (`release/`)** | **~1,206 MB** | **340.2 MB** | **3.5× smaller** |

### Serving Hardening & Cross-Platform Guarantees (`app.py`, `predict.py`, `config.py`)
* **Concurrency & Thread-Safe PNG Export:** `VenoScanEngine` guards GPU inference and LayerCAM backward passes behind `threading.Lock()`. PNG triage report rendering (`render_triage_card_bytes`) uses Matplotlib's object-oriented `Figure` + `FigureCanvasAgg` API (zero global `pyplot` state) to generate a verified 2-row clinical card with `93+ px` horizontal label clearance.
* **Strict Input Validation & HTTP Semantics:** Rejects empty lists, corrupt base64 payloads, and `<16×16` images with clean `HTTP 400` UTF-8 JSON responses (`ensure_ascii=False`), caps uploads at `30 MB` (`HTTP 413`), reserves `HTTP 500` strictly for unexpected server errors, and swallows client disconnects cleanly.
* **Cross-Platform Device Abstraction:** Automatically routes execution across **NVIDIA CUDA** (`bf16`/`fp16`), **Apple Silicon Metal (`MPS`)**, and **CPU** (`float32`, defaulting to Fast 1-View mode + single-backbone Stage-3 LayerCAM), with `_disable_cuda_amp()` preventing non-CUDA autocast warnings.
* **Zero-Trace Cache Isolation:** Importing `config` first in every script redirects `TORCH_HOME`, `HF_HOME`, `TIMM_CACHE_DIR`, `YOLO_CONFIG_DIR`, and `MPLCONFIGDIR` strictly inside `<repo>/.cache/`.

---

## 14. Architectural Limitations, Clinical Boundaries & Future Directions

To support transparent scientific reporting and safe real-world deployment, four known system boundaries should be explicitly acknowledged:

1. **Closed-Set Taxonomy (`1,784` Species):** Although `1,784` species cover the vast majority of medically important snakes worldwide, newly described or ultra-rare endemic species absent from SnakeCLEF 2023 map to their closest morphological relatives in the softmax distribution.
2. **Captive / Escaped Specimens & `VenoScan-Geo`:** Because `VenoScan-Geo` downweights non-native species via $\log P(c \mid s)$, exotic pet-trade or zoo escapes encountered outside their native continent should always be evaluated in **Visual-Only Mode** (leave the Country selector blank).
3. **Country-Level Spatial Granularity:** Large, ecologically diverse nations (e.g., Brazil, India, Australia, United States) span deserts, rainforests, and temperate zones within a single ISO-2 code. Conditioning priors on GPS coordinates, elevation, and IUCN/GBIF range polygons is a natural next step.
4. **Triage Decision Support vs. Clinical Diagnosis:** VenoScan predicts visual toxicity risk and candidate species identity—it does **not** diagnose clinical envenomation (dry bites vs. systemic envenomation) or prescribe antivenom dosage. Hospital clinical symptoms, coagulation panels, and physician judgment remain mandatory.