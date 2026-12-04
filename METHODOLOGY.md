# VenoScan & VenoScan-Geo — Research Methodology

**Multi-Task Pure-Convolutional Snakebite Envenomation Triage, 1,784-Species Taxonomic Identification, Validation-Frozen Bayesian Calibration, and Sink-Free Spatial Attribution**

> **Companion Documentation:** [Quick Start & Headline Benchmarks (`README.md`)](README.md) · [System Specification (`ARCHITECTURE.md`)](ARCHITECTURE.md) · [Developer & Reproduction Handbook (`PROJECT_GUIDE.md`)](PROJECT_GUIDE.md)

---

## Abstract

Emergency clinical management of snakebite envenoming—designated by the World Health Organization (WHO) as a Category A Neglected Tropical Disease [1]—suffers from severe visual ambiguity in field encounters. Treating venomous vs. harmless triage as an isolated binary classification problem fails because *medical importance* is a polyphyletic clinical property distributed across morphologically disparate families (*Elapidae*, *Viperidae*, *Atractaspididae*, and rear-fanged *Colubridae*), whereas hundreds of harmless species evolve high-fidelity Batesian mimicry [3]. This monograph presents the complete methodology of **VenoScan** and **VenoScan-Geo**, an end-to-end **pure-convolutional** visual decision-support framework trained and evaluated on **168,262 verified RGB field photographs** (`93,615` independent sightings across **1,784 global snake species**) from the official SnakeCLEF 2023 benchmark [4]–[6] paired with WHO Medically Important Venomous Snakes (MIVS) clinical labels [2]. Our pipeline integrates: (i) strict `observation_id`-grouped partitioning (`StratifiedGroupKFold`, zero encounter leakage); (ii) Stage-1 `YOLOv8m-oiv7` object localization (`58.0%` mean background clutter removal) with exact RGB channel parity and a two-tier non-snake safety gate; (iii) biologically constrained augmentation preserving aposematic coloration alongside `20×`-capped inverse-$\sqrt{N_s}$ sampling; (iv) a heterogeneous `80/20` pure-CNN ensemble pairing `ConvNeXt-V2-Base` (`88.7M`) with `EfficientNetV2-M` (`54.1M`) equipped with float32-guarded `GAP ⊕ Safe-GeM` pooling and dual prediction heads; (v) a three-term `ClinicalDualHeadLoss` enforcing zero label-smoothing probability leakage from venomous ground truth onto harmless taxa; (vi) validation-frozen three-parameter Dual-Head Platt scaling (`ECE = 0.0051`, `Brier = 0.0226`), Dirichlet-smoothed 209-country Bayesian priors ($\alpha = 2.0, \beta = 0.75$), and dual-space multi-angle observation pooling; and (vii) verdict-signed Dual-Backbone `LayerCAM` eliminating FCMAE Stage-4 corner-sink artifacts. Evaluated in a single blind pass on the official held-out SnakeCLEF 2023 test split (`14,117` images / `7,816` sightings), **Mode 4 (`VenoScan-Geo + Multi-Angle`)** achieves **`96.55%` accuracy**, **`94.86%` venomous recall**, **`0.9925` ROC-AUC**, **`0.9773` PR-AUC**, **`76.42%` Top-1 / `92.67%` Top-5** exact 1,784-species accuracy, and **`99.03` clinical cost per 1,000 sightings**—reducing clinical triage cost by **`81.1%`** relative to a calibrated `ResNet-50` baseline (`523.98`, $p = 0.0020$).

---

## Table of Contents

1. [Problem Formulation, Asymmetric Clinical Cost & 4 Deployment Modes](#1-problem-formulation-asymmetric-clinical-cost--4-deployment-modes)
2. [Dataset Curation, Integrity Auditing & Zero-Leakage Protocol](#2-dataset-curation-integrity-auditing--zero-leakage-protocol)
3. [Stage-1 Object Localization, RGB Parity & Live Non-Snake Safety Gate](#3-stage-1-object-localization-rgb-parity--live-non-snake-safety-gate)
4. [Biologically Safe Preprocessing & Long-Tail Sampling](#4-biologically-safe-preprocessing--long-tail-sampling)
5. [Pure-CNN Architectural Ladder & `GAP ⊕ Safe-GeM` Dual-Head Topology](#5-pure-cnn-architectural-ladder--gap--safe-gem-dual-head-topology)
6. [Clinical Multi-Task Loss Function (`ClinicalDualHeadLoss`)](#6-clinical-multi-task-loss-function-clinicaldualheadloss)
7. [Three-Stage Progressive Training & Optimization Protocol](#7-three-stage-progressive-training--optimization-protocol)
8. [Post-Hoc Ensembling, Dual-Head Platt Calibration, Bayesian Country Prior & Multi-Angle Pooling](#8-post-hoc-ensembling-dual-head-platt-calibration-bayesian-country-prior--multi-angle-pooling)
9. [Sink-Free Explainable AI (`Signed Dual-Backbone LayerCAM`)](#9-sink-free-explainable-ai-signed-dual-backbone-layercam)
10. [Evaluation Metrics, Paired Bootstrap Significance & Edge Deployment Engineering](#10-evaluation-metrics-paired-bootstrap-significance--edge-deployment-engineering)
11. [Complete Methodology Figure & Table Index](#11-complete-methodology-figure--table-index)
12. [IEEE References](#12-ieee-references)

---

## 1. Problem Formulation, Asymmetric Clinical Cost & 4 Deployment Modes

### 1.1 Mathematical Encounter Model

Let an unseen snake encounter (sighting) $E_i$ consist of $M_i \in \{1, \dots, 6\}$ field photographs $\mathcal{I}_i = \{I_{i,1}, \dots, I_{i,M_i}\}$ sharing a unique field observation identifier $o_i$, accompanied by an optional ISO 3166-1 alpha-2 country code $c_i \in \mathcal{C} \cup \{\varnothing\}$, where $|\mathcal{C}| = 209$ denotes the set of countries observed during training (`config.py`, `evaluate.py`). Each encounter has two coupled ground-truth labels:

1. **Fine-grained species identity:** $y_i^{\text{sp}} \in \mathcal{S} = \{0, 1, \dots, K - 1\}$ over $K = 1{,}784$ global snake species (`species_map.json`).
2. **WHO Medically Important Venomous Snake (MIVS) status:** $y_i^{\text{bin}} \in \{0, 1\}$, determined by the deterministic taxonomic partition $\mathcal{S} = \mathcal{V} \sqcup \mathcal{H}$, where $|\mathcal{V}| = 285$ species (`15.98%`) are designated medically important venomous (`MIVS = 1`) and $|\mathcal{H}| = 1{,}499$ species (`84.02%`) are designated non-medically-important / harmless (`MIVS = 0`) via binary indicator vector $\mathbf{m}_{\mathcal{V}} \in \{0, 1\}^{1784}$ [2].

Given $(E_i, c_i)$, the system must jointly estimate (i) a well-calibrated venomous envenomation probability $\hat{p}_i \in [0, 1]$, (ii) a binary triage decision $\hat{y}_i = \mathbb{1}[\hat{p}_i \ge \tau^*] \in \{0, 1\}$, (iii) a normalized posterior distribution $\hat{\mathbf{p}}_i^{\text{sp}} \in \Delta^{K-1}$ over all $1{,}784$ species, and (iv) a spatial attribution map $M_{\text{ens}}(I_{i,m}) \in [0, 1]^{384 \times 384}$ explaining the anatomical evidence behind $\hat{y}_i$.

![Complete VenoScan and VenoScan-Geo End-to-End Architecture Artwork](results/figures/meth_fig1_end_to_end_architecture.png)

### 1.2 Asymmetric Clinical Cost & Bayes Decision Theory Optimal Threshold

In emergency medicine, discharging an envenomed patient (**False Negative, FN**) risks delayed antivenom administration, systemic coagulopathy, neurotoxic respiratory paralysis, irreversible tissue necrosis, or mortality [1], whereas admitting a patient bitten by a harmless snake (**False Positive, FP**) incurs bounded hospital observation and laboratory monitoring costs. Following the SnakeCLEF medical risk benchmark [4], [5] (`FN_COST = 5.0`, `FP_COST = 2.0` in `config.py`), clinical triage loss is quantified per $1{,}000$ encounters as:

$$
\text{Cost/1k} = \frac{1000}{N}\Big(C_{\text{FN}} \cdot \text{FN} + C_{\text{FP}} \cdot \text{FP}\Big), \qquad C_{\text{FN}} = 5.0, \quad C_{\text{FP}} = 2.0
$$

Under classic cost-sensitive **Bayes Decision Theory** [15], if $\hat{p} = P(y^{\text{bin}} = 1 \mid E, c)$ is a calibrated posterior probability, the expected conditional risk of predicting $\hat{y} = 1$ (`VENOMOUS`) is $R(\hat{y}=1 \mid E, c) = C_{\text{FP}}(1 - \hat{p})$, while the expected conditional risk of predicting $\hat{y} = 0$ (`HARMLESS`) is $R(\hat{y}=0 \mid E, c) = C_{\text{FN}}\,\hat{p}$ (with zero cost assigned to true positives and true negatives). Predicting `VENOMOUS` minimizes expected clinical loss if and only if $R(\hat{y}=1 \mid E, c) \le R(\hat{y}=0 \mid E, c)$:

$$
C_{\text{FP}}\,(1 - \hat{p}) \le C_{\text{FN}}\,\hat{p} \iff \hat{p} \ge \tau_{\text{Bayes}} = \frac{C_{\text{FP}}}{C_{\text{FN}} + C_{\text{FP}}} = \frac{2.0}{5.0 + 2.0} = \frac{2}{7} \approx 0.2857
$$

By Contrast, applying a naive symmetric $\tau = 0.50$ threshold implicitly assumes $C_{\text{FN}} = C_{\text{FP}}$, systematically under-triaging venomous snakes whenever $\hat{p} \in [0.2857, 0.50)$. Crucially, $\tau_{\text{Bayes}} = 2/7$ holds *only* when $\hat{p}$ is probability-calibrated; consequently, VenoScan fits explicit post-hoc Platt calibrators and sweeps $\tau^*$ strictly on the held-out validation set (Section 8), providing an empirical check on calibration quality.

### 1.3 Factorial 4-Mode Clinical Deployment Design

Real-world triage spans heterogeneous operational contexts: hikers or poison-control hotlines may upload a single standalone image without GPS/country metadata, whereas emergency rooms (ERs) routinely know the patient's country and can photograph multiple angles of a specimen brought in by bystanders. VenoScan formalizes a $2 \times 2$ factorial deployment matrix (**Table 1**) across input cardinality ($M = 1$ Single-Photo vs. $M \ge 1$ Multi-Angle Sighting) and geographic conditioning ($c = \varnothing$ Visual-Only vs. $c \in \mathcal{C}$ Geolocation Prior):

**Table 1 — Verified VenoScan 4-Mode Factorial Deployment Matrix on the Held-Out Blind SnakeCLEF 2023 Test Split**

| Deployment Mode | Input Granularity ($N$) | Country Prior | Acc (%) | Venomous Recall (%) | Spec (%) | PR-AUC | ROC-AUC | 1,784-Sp Top-1 / Top-5 (%) | Cost / 1k ↓ | Val-Frozen $\tau^*$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Mode 1: VenoScan Base** *(Single-Photo, Visual)* | Single Photo (`14,117`) | None ($\beta = 0$) | 93.92 | 90.21 | 94.75 | 0.9351 | 0.9788 | 58.53 / 78.95 | 175.67 | `0.255` |
| **Mode 2: VenoScan + Multi-Angle** *(Visual)* | Multi-Angle (`7,816`) | None ($\beta = 0$) | 94.88 | 92.42 | 95.48 | 0.9534 | 0.9848 | 64.44 / 84.24 | 146.49 | `0.280` |
| **Mode 3: VenoScan-Geo** *(Single-Photo + Country)* | Single Photo (`14,117`) | 209-Country ($\beta = 0.75$) | 95.63 | 92.91 | 96.24 | 0.9633 | 0.9891 | 71.59 / 89.93 | 126.51 | `0.280` |
| **Mode 4: VenoScan-Geo + Multi-Angle** *(Full ER)* | Multi-Angle (`7,816`) | 209-Country ($\beta = 0.75$) | **96.55** | **94.86** | **96.95** | **0.9773** | **0.9925** | **76.42 / 92.67** | **99.03** | `0.290` |

![VenoScan 4-Mode Clinical Deployment Matrix](results/figures/fig14_venoscan_4mode_matrix.png)

---

## 2. Dataset Curation, Integrity Auditing & Zero-Leakage Protocol

### 2.1 Benchmark Provenance & Multi-Threaded Image Audit (`prepare_data.py`)

All models are developed on the official **SnakeCLEF 2023 (`medium_size`, 500px)** iNaturalist field benchmark [4], [6] joined with the WHO MIVS species table (`venomous_status_list.csv`) [2]. To preserve uniform citizen-science photographic provenance across splits, only the primary iNaturalist training metadata (`SnakeCLEF2023-TrainMetadata-iNat.csv`, `154,301` raw rows) and the official SnakeCLEF evaluation split (`SnakeCLEF2023-ValMetadata.csv`, `14,117` raw rows, held out strictly as our **Blind Test** set) are used.

Before partitioning, `prepare_data.py` executes a 16-thread disk and bitstream audit (`ThreadPoolExecutor(max_workers=16)`), verifying non-zero file size and decoding every JPEG header/stream via `PIL.Image.verify()` (`dataset_summary.json`):

* **Primary iNaturalist pool:** `154,301` raw records $\to$ **`154,145` verified RGB images** (`156` missing files dropped; **`0` corrupt JPEGs**).
* **Official Blind Test split:** `14,117` raw records $\to$ **`14,117` verified RGB images** (`0` missing; **`0` corrupt JPEGs**).
* **Combined verified corpus:** **`168,262` image records** referencing **`168,257` unique file paths** (`5` duplicate metadata rows confined strictly within-split; `0` cross-split path collisions) across **`93,615` unique sightings** (`1.80` images/sighting on average).

### 2.2 Dual Imbalance Structure: Binary Cost Asymmetry & Taxonomic Long Tail

The verified corpus exhibits two compounding statistical imbalances (**Fig. 7**):

1. **Binary Toxicity Imbalance (`4.29 : 1`):** Across all `168,262` images, `136,470` (`81.11%`) are harmless and `31,792` (`18.89%`) are medically important venomous. A degenerate classifier that predicts `HARMLESS` for every input achieves a misleading `81.62%` blind-test accuracy (`81.06%` on validation) while missing `100%` of venomous snakes (`Cost/1k = 919.10` on blind test; `947.05` on validation).
2. **Power-Law Species Long Tail (`1,784` Classes):** Training sample counts $N_s$ span orders of magnitude across `1,784` species (`mean = 74.1` images/species overall; `87.8` images/venomous species vs. `71.4` images/harmless species), with abundant temperate species exceeding $1{,}000$ images while rare tropical endemics contain fewer than $10$ examples. Validation and Blind Test splits preserve natural field prevalence untouched.

### 2.3 Observation-Grouped Partitioning & Zero-Leakage Guarantee

Because field observers frequently upload multiple consecutive photographs of the **same individual snake** under one `observation_id`, naive image-level random splitting leaks near-duplicate angles, identical substrates, and identical lighting conditions between training and evaluation sets—artificially inflating accuracy. `prepare_data.py` eliminates encounter leakage in two deterministic stages:

1. **Train–Test Disjointness Check:** Removes any `observation_id` in the `154,145`-image pool that appears in the official Blind Test set (`dropped_test_overlap_rows = 0` in `dataset_summary.json`).
2. **Group-Stratified Train–Validation Partition:** Splits the `154,145`-image pool using `StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42)` grouped by `observation_id` and stratified by `venomous` (`6/7` Train = `85.7%`, `1/7` Validation = `14.3%`), followed by explicit runtime assertions enforcing pairwise disjointness across sighting sets $\mathcal{O}_{\text{train}}$, $\mathcal{O}_{\text{val}}$, and $\mathcal{O}_{\text{test}}$:

$$
\mathcal{O}_{\text{train}} \cap \mathcal{O}_{\text{val}} = \emptyset, \qquad
\mathcal{O}_{\text{train}} \cap \mathcal{O}_{\text{test}} = \emptyset, \qquad
\mathcal{O}_{\text{val}} \cap \mathcal{O}_{\text{test}} = \emptyset
$$

Contiguous class indices `0..1783` (`species_map.json`) are fit strictly on `train.csv` (mapping any unseen validation/test `class_id` to `-100`; verified **`0` unseen species images** in both `val.csv` and `test.csv`), summarized in **Table 2**.

**Table 2 — Leakage-Free Dataset Partition & Audit Summary (`data/processed/dataset_summary.json`)**

| Split | Provenance | Verified Images | Unique Sightings (`observation_id`) | Unique Species | Harmless (`0`) | Venomous (`1`) | Venomous (%) | Unseen Species |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train** | iNaturalist Pool (`6/7`) | 132,124 | 73,545 | 1,784 | 107,098 | 25,026 | 18.94% | 0 |
| **Validation** | iNaturalist Pool (`1/7`) | 22,021 | 12,254 | 1,529 | 17,850 | 4,171 | 18.94% | 0 |
| **Blind Test** | Official SnakeCLEF Val | 14,117 | 7,816 | 1,599 | 11,522 | 2,595 | 18.38% | 0 |
| **Total Corpus** | **100% PIL-Verified** | **168,262** | **93,615** | **1,784** | **136,470** | **31,792** | **18.89%** | **0** |

![SnakeCLEF 2023 Dataset EDA and Localization Histograms](results/figures/fig7_dataset_eda_histograms.png)

---

## 3. Stage-1 Object Localization, RGB Parity & Live Non-Snake Safety Gate

### 3.1 Offline Dataset Localization (`detect_boxes.py`)

Unconstrained wildlife photographs routinely capture snakes occupying $< 30\%$ of the frame amid leaf litter, rock crevices, branches, or asphalt. Resizing full frames directly to $224 \times 224$ or $384 \times 384$ destroys sub-millimeter diagnostic traits (loreal heat pits, supraocular scales, keeled dorsal rows) and encourages shortcut learning on habitat backgrounds.

Rather than duplicating ~15 GB of cropped JPEGs on disk, `detect_boxes.py` runs **`YOLOv8m-oiv7`** [13]—pretrained on Google Open Images V7 (`600` classes including explicit `Snake` and `Reptile` categories) [12]—at `imgsz = 512` across all `168,257` unique EXIF-transposed RGB images (`batch_size = 64`, 8 loader threads, resume-safe flushing every `2,048` images; `14m 51s` wall time on RTX 5070 at `188.65 img/s`). Detections are selected hierarchically (highest-confidence `Snake` class first, `Reptile` class fallback second) down to `YOLO_SAVE_CONF = 0.10` and stored in `data/processed/crop_boxes.csv` (`13.8 MB`). At the active operating threshold `YOLO_USE_CONF = 0.20` (`config.py`):

* **Localized snake crops (`conf ≥ 0.20`):** **`85,953` images (`51.08%`)** (`85,953` `Snake`, `0` `Reptile`), discarding a mean **`58.0%`** of surrounding background area (`1 - area_ratio`).
* **Camouflage full-frame fallbacks (`conf < 0.20`):** **`82,304` images (`48.92%`)** retain the full image safely rather than risking an erroneous crop on background twigs or stones.

### 3.2 Dynamic Training Margin Jitter vs. Deterministic Evaluation Margin

Given image dimensions $(W, H)$ and a detected box $(x_1, y_1, x_2, y_2)$ with confidence $c_{\text{box}} \ge 0.20$ and box dimensions $w_b = x_2 - x_1 \ge 16$, $h_b = y_2 - y_1 \ge 16$, `SnakeDataset._crop_with_margin` (`dataset.py`) expands the box symmetrically by fractional margin $m$ so peripheral anatomy (viper snouts, spread *Naja* hoods, *Crotalus* rattles) is never severed:

$$
x_1' = \max\!\big(0,\, \lfloor x_1 - m \cdot w_b \rceil\big), \qquad
y_1' = \max\!\big(0,\, \lfloor y_1 - m \cdot h_b \rceil\big)
$$

$$
x_2' = \min\!\big(W,\, \lfloor x_2 + m \cdot w_b \rceil\big), \qquad
y_2' = \min\!\big(H,\, \lfloor y_2 + m \cdot h_b \rceil\big)
$$

* **Stochastic Training Jitter (`is_train = True`):** Draws $m \sim \mathcal{U}(0.05, 0.25)$ (`CROP_MARGIN_TRAIN`) independently on every epoch access, immunizing the downstream CNNs against bounding-box tightness variance.
* **Deterministic Evaluation & Serving (`is_train = False`):** Fixes $m = 0.15$ (`CROP_MARGIN_EVAL`) across `evaluate.py`, `gradcam.py`, and `predict.py` (retaining the full frame if $x_2' - x_1' < 16$ or $y_2' - y_1' < 16$).

### 3.3 PIL RGB Channel Parity & Two-Tier Live Non-Snake Safety Gate (`predict.py`)

Two subtle deployment failure modes are prevented explicitly in `predict.py`:

1. **PIL RGB vs. OpenCV BGR Channel Parity:** Ultralytics `YOLO.predict()` interprets raw `np.ndarray` inputs as OpenCV **BGR** arrays (inverting Red and Blue channels) while interpreting `PIL.Image` instances as **RGB**. Because `detect_boxes.py` ran offline localization on `PIL.Image` objects, `VenoScanEngine.detect_and_crop` wraps every live input via `Image.fromarray(img_np)` at `imgsz = 512` (`conf = 0.08, iou = 0.50`), guaranteeing **exact channel and resolution parity** between offline training boxes and live inference.
2. **Two-Tier Non-Snake Out-of-Distribution (OOD) Safety Gate:** Closed-set classifiers forced to score non-snake uploads (e.g., household pets, vehicles, human hands, furniture) yield meaningless softmax posteriors. `predict.py` partitions Open Images V7 classes into `REPTILE_SAFE_KEYWORDS` (`snake`, `reptile`, `lizard`, `worm`, `caterpillar`, `crocodile`, `alligator`, `tortoise`, `turtle`, `animal`) and `80+` `NON_SNAKE_KEYWORDS`. A photograph triggers `non_snake_warning` if and only if:
   * **Tier 1 (Zero Wildlife Evidence):** Zero candidate boxes from `REPTILE_SAFE_KEYWORDS` appear even at ultra-permissive confidence `conf ≥ 0.08`; **and**
   * **Tier 2 (High-Confidence Non-Snake Object):** At least one `NON_SNAKE_KEYWORDS` object is detected at `conf ≥ 0.65`.
   In multi-angle encounters ($M \ge 2$), rejection occurs **only if all $M$ uploaded angles** satisfy `non_snake_warning` (`all(...)`), preventing false rejection when one angle contains a clear snake and another shows habitat context, while preserving a one-click `force_full_frame` clinical override.

---

## 4. Biologically Safe Preprocessing & Long-Tail Sampling

### 4.1 EXIF Orientation & Biologically Safe Augmentation (`dataset.py`)

Smartphone field images frequently encode $90^\circ / 180^\circ / 270^\circ$ sensor rotation in EXIF tags rather than pixel order. Every loader in the repository (`detect_boxes.py`, `dataset.py`, `gradcam.py`, `predict.py`, `app.py`) applies `ImageOps.exif_transpose(img).convert("RGB")` prior to coordinate lookup or tensor conversion.

Image augmentations (`albumentations` [21]) follow a two-regime curriculum in `build_transforms` (`dataset.py`):

* **Stage-2 Standard Training (`224 × 224`, `light_aug = False`):** `RandomResizedCrop(size=(224, 224), scale=(0.75, 1.0), ratio=(0.85, 1.15), p=1.0)` $\to$ `HorizontalFlip(p=0.5)` $\to$ `Rotate(limit=25, border_mode=BORDER_REFLECT_101, p=0.5)` $\to$ `RandomBrightnessContrast(0.15, 0.15, p=0.5)` $\to$ `MotionBlur(blur_limit=(3, 5), p=0.15)` $\to$ `CoarseDropout(num_holes_range=(1, 6), hole_height_range=(0.05, 0.15), hole_width_range=(0.05, 0.15), p=0.3)` $\to$ `Normalize(mean, std)` $\to$ `ToTensorV2()`.
* **Stage-3 High-Resolution Polish (`384 × 384`, `light_aug = True`):** `RandomResizedCrop(size=(384, 384), scale=(0.85, 1.0), ratio=(0.9, 1.1), p=1.0)` $\to$ `HorizontalFlip(p=0.5)` $\to$ `Rotate(limit=15, border_mode=BORDER_REFLECT_101, p=0.4)` $\to$ `RandomBrightnessContrast(0.10, 0.10, p=0.4)` $\to$ `Normalize(mean, std)` $\to$ `ToTensorV2()`. Removing motion blur and cutout occlusion during Stage-3 polish allows high-resolution convolutional filters to lock onto clean micro-scale geometry.
* **Biological Invariance Constraint (No Hue Jitter, No MixUp):** Standard ImageNet recipes apply aggressive `HueSaturationValue` shifts and cross-class `MixUp`/`CutMix`. In herpetology, **hue order and ring adjacency are taxonomically diagnostic**: shifting yellow/red hue or alpha-blending an image of a deadly *Micrurus* coral snake with a harmless *Lampropeltis* milksnake destroys aposematic signal integrity and corrupts ground-truth toxicity supervision. Both operations are strictly excluded.
* **Per-Backbone Normalization:** Resolved dynamically via `timm.data.resolve_model_data_config` (`model.py`) and persisted inside every `.pt` checkpoint: ImageNet statistics `mean = (0.485, 0.456, 0.406)`, `std = (0.229, 0.224, 0.225)` for `CustomScratchCNN`, `ResNet-50`, and `ConvNeXt-V2`; symmetric Inception-style statistics `mean = (0.5, 0.5, 0.5)`, `std = (0.5, 0.5, 0.5)` for `tf_efficientnetv2_m.in21k_ft_in1k`.

### 4.2 `20×`-Capped Inverse-Square-Root Long-Tail Sampler

Under uniform random sampling on `train.csv`, head species dominate gradient updates while rare venomous species appear only a few times per epoch; conversely, pure inverse-frequency sampling ($1 / N_s$) over-samples singleton classes by $> 100\times$, causing severe overfitting. For all dual-head runs (`Exp 5–7`), `build_species_sampler` (`dataset.py`) draws `132,124` samples per epoch with replacement using `20×`-capped inverse-square-root weights (`SAMPLER_MAX_WEIGHT_RATIO = 20.0`):

$$
w_{\text{raw}}(s) = \frac{1}{\sqrt{N_s}}, \qquad
w(s) = \min\!\Big(w_{\text{raw}}(s),\; 20.0 \cdot \min_{j \in \mathcal{S}} w_{\text{raw}}(j)\Big)
$$

This square-root temperament elevates tail venomous species into every training epoch while bounding maximum repetition variance.

---

## 5. Pure-CNN Architectural Ladder & `GAP ⊕ Safe-GeM` Dual-Head Topology

### 5.1 Pure-CNN Inductive Bias & Complementary Backbone Diversity

VenoScan deliberately employs **pure convolutional neural networks** across its entire experimental ladder (**Table 3**) rather than Vision Transformers (ViTs):

1. **Translation-Equivariant Local Scale Filtering:** Fine-grained ophidian diagnostics—rostral and loreal shields, labial scale counts, dorsal keel ridges, and narrow tri-color rings—are localized high-frequency textures naturally captured by hierarchical convolutional kernels without patch-boundary tokenization artifacts or $O(N^2)$ self-attention complexity.
2. **Seamless Multi-Resolution Transfer (`224 → 384`):** Pure-CNN weights trained at $224 \times 224$ (`7 × 7` terminal grid) transfer directly to $384 \times 384$ (`12 × 12` terminal grid, **$2.94\times$ spatial area**) without interpolating fixed 2D positional embeddings.
3. **Architectural Diversity in the `80/20` Production Ensemble:**
   * **Hero Member (`80%`, `ConvNeXt-V2-Base`, `88.7M` params) [10]:** Pretrained via Fully Convolutional Masked Autoencoders (**FCMAE**) + ImageNet-22k $\to$ ImageNet-1k at $384\text{px}$ (`convnextv2_base.fcmae_ft_in22k_in1k_384`). Large `7 × 7` depthwise kernels provide wide local receptive fields for body posture and banding geometry, while Global Response Normalization (**GRN**) prevents feature collapse across channels.
   * **Partner Member (`20%`, `EfficientNetV2-M`, `54.1M` params) [11]:** Pretrained on ImageNet-21k $\to$ ImageNet-1k (`tf_efficientnetv2_m.in21k_ft_in1k`). Early `Fused-MBConv` stages (`3 × 3` dense convolutions) paired with inverted-residual `MBConv` blocks and Squeeze-and-Excitation (**SE**) channel attention capture complementary high-frequency edge and scale-texture representations under an independent normalization regime.

**Table 3 — Complete Pure-CNN Architectural & Tensor Specification Across All 9 Ablation Runs (`model.py`, `train.py`)**

| Exp ID | Architecture (`timm` Identifier [26]) | Params | Drop Path | Input Size | Backbone Output $\mathbf{F}$ | Pooling & Norm | Pooled Dim | Heads (`z_sp`, `z_bin`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Exp 1** | `CustomScratchCNN` (`5× [Conv3×3-BN-SiLU]×2 + MaxPool`) | 4.7M | 0.0 | `224×224` | `512 × 7 × 7` | `GAP` (no LN) | `512` | `Drop(0.3)→Lin(512,1)` |
| **Exp 2** | `resnet50.a1_in1k` [7], [8] | 25.6M | 0.0 | `224×224` | `2048 × 7 × 7` | `LayerNorm(GAP)` | `2,048` | `Drop(0.2)→Lin(2048,1)` |
| **Exp 3** | `convnextv2_tiny.fcmae_ft_in22k_in1k_384` (Raw) [10] | 28.6M | 0.2 | `224×224` | `768 × 7 × 7` | `LayerNorm(GAP)` | `768` | `Drop(0.2)→Lin(768,1)` |
| **Exp 4** | `convnextv2_tiny.fcmae_ft_in22k_in1k_384` (YOLO) [10] | 28.6M | 0.2 | `224×224` | `768 × 7 × 7` | `LayerNorm(GAP)` | `768` | `Drop(0.2)→Lin(768,1)` |
| **Exp 5** | `convnextv2_tiny.fcmae_ft_in22k_in1k_384` (Dual) [10] | 28.6M | 0.2 | `224×224` | `768 × 7 × 7` | `LN(GAP ⊕ SafeGeM)` | `1,536` | `1,784-Sp` + `512-MLP Bin` |
| **Exp 6a** | `convnextv2_base.fcmae_ft_in22k_in1k_384` [10] | 88.7M | 0.2 | `224×224` | `1024 × 7 × 7` | `LN(GAP ⊕ SafeGeM)` | `2,048` | `1,784-Sp` + `512-MLP Bin` |
| **Exp 6b** | **`convnextv2_base.fcmae_ft_in22k_in1k_384`** *(Hero 80%)* | **88.7M** | **0.2** | **`384×384`** | **`1024 × 12 × 12`** | **`LN(GAP ⊕ SafeGeM)`** | **`2,048`** | **`1,784-Sp` + `512-MLP Bin`** |
| **Exp 7a** | `tf_efficientnetv2_m.in21k_ft_in1k` [11] | 54.1M | 0.2 | `224×224` | `1280 × 7 × 7` | `LN(GAP ⊕ SafeGeM)` | `2,560` | `1,784-Sp` + `512-MLP Bin` |
| **Exp 7b** | **`tf_efficientnetv2_m.in21k_ft_in1k`** *(Partner 20%)* | **54.1M** | **0.2** | **`384×384`** | **`1280 × 12 × 12`** | **`LN(GAP ⊕ SafeGeM)`** | **`2,560`** | **`1,784-Sp` + `512-MLP Bin`** |

### 5.2 Float32-Guarded `GAP ⊕ Safe-GeM` Pooling & Dual-Head Architecture (`model.py`)

Standard Global Average Pooling ($\mathbf{g}_{\text{GAP}}(\mathbf{F}) = \frac{1}{H'W'}\sum_{u,v}\mathbf{F}_{:,u,v} \in \mathbb{R}^C$) weights all $H' \times W'$ spatial cells uniformly, diluting localized venomous anatomy (e.g., a triangular viper head occupying `2 × 2` cells inside a `12 × 12` feature map). Generalized Mean (**GeM**) pooling [14] introduces a learnable exponent $p$ interpolating smoothly between average pooling ($p = 1$) and max pooling ($p \to \infty$).

However, modern `ConvNeXt-V2` and `EfficientNetV2` backbones emit **signed (negative) pre-pooling activations** via GELU/SiLU and LayerNorm/GRN, and execute under `bfloat16` mixed precision: computing $\mathbf{F}^p$ for fractional $p \approx 3.0$ on negative values yields complex/NaN outputs, while near-zero activations $x \to 0^+$ produce exploding backward gradients $\frac{\partial}{\partial x} x^p = p x^{p-1}$ or `bfloat16` underflow. `SafeGeM` (`model.py`) disables CUDA autocast (`_disable_cuda_amp`) to execute strictly in `float32`, rectifies negative activations, clamps away from zero at $\epsilon = 10^{-6}$, and bounds learnable $p \in [1.0, 6.0]$ ($p_0 = 3.0$):

$$
\mathbf{g}_{\text{GeM}}(\mathbf{F}) = \left(\frac{1}{H' W'} \sum_{u=1}^{H'} \sum_{v=1}^{W'} \max\!\big(\epsilon,\, \text{ReLU}(\mathbf{F}_{:,u,v})\big)^{\,p}\right)^{\!1/p} \in \mathbb{R}^C, \qquad p = \text{clip}(p_{\text{learn}},\, 1.0,\, 6.0), \quad \epsilon = 10^{-6}
$$

Concatenating $\mathbf{g}_{\text{GAP}}$ (holistic body/coloration context) with $\mathbf{g}_{\text{GeM}}$ (focal cranial/scale peaks) followed by `LayerNorm` produces a $2C$-dimensional shared representation $\mathbf{h} \in \mathbb{R}^{2C}$, which feeds two specialized heads (**Fig. M2**):

$$
\mathbf{h} = \text{LayerNorm}\!\Big(\big[\,\mathbf{g}_{\text{GAP}}(\mathbf{F}) \;\|\; \mathbf{g}_{\text{GeM}}(\mathbf{F})\,\big]\Big) \in \mathbb{R}^{2C}
$$

$$
\mathbf{z}_{\text{sp}} = \mathbf{W}_{\text{sp}}\,\text{Dropout}_{0.2}(\mathbf{h}) + \mathbf{b}_{\text{sp}} \in \mathbb{R}^{1784}, \qquad
z_{\text{bin}} = \mathbf{w}_{\text{bin},2}^{\top}\,\text{Dropout}_{0.3}\!\Big(\text{SiLU}(\mathbf{W}_{\text{bin},1}\mathbf{h} + \mathbf{b}_{\text{bin},1})\Big) + b_{\text{bin},2} \in \mathbb{R}
$$

where $\mathbf{W}_{\text{bin},1} \in \mathbb{R}^{512 \times 2C}$ provides a dedicated nonlinear `512`-unit bottleneck for binary toxicity abstraction.

![Dual-Head Pure-CNN Topology, GAP + Safe-GeM and ClinicalDualHeadLoss Schematic](results/figures/meth_fig2_dual_head_topology_and_loss.png)

---

## 6. Clinical Multi-Task Loss Function (`ClinicalDualHeadLoss`)

Single-head baselines (`Exp 1–4`) minimize float32 binary cross-entropy (`StandardBinaryLoss`). Dual-head architectures (`Exp 5–7`) optimize **`ClinicalDualHeadLoss`** (`model.py`) entirely inside forced `float32` precision (`_disable_cuda_amp`) to prevent `bfloat16` precision loss in focal powers and 1,784-way log-softmax sums:

$$
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{bin}} + \lambda_{\text{sp}}\,\mathcal{L}_{\text{sp}} + \lambda_{\text{cons}}\,\mathcal{L}_{\text{cons}}, \qquad \lambda_{\text{sp}} = 0.6, \quad \lambda_{\text{cons}} = 0.2
$$

### 6.1 Asymmetric Clinical Focal Binary Loss ($\mathcal{L}_{\text{bin}}$)

Standard BCE is dominated by the `81.1%` harmless majority class. Combining Lin et al.'s Focal Loss modulation $(1 - p_t)^{\gamma}$ [18] with exact clinical cost weighting $\alpha_+ = C_{\text{FN}} / C_{\text{FP}} = 5.0 / 2.0 = 2.5$ (`FOCAL_POS_WEIGHT = 2.5`, `FOCAL_GAMMA = 2.0`) concentrates gradient updates on hard, visually cryptic venomous snakes and high-similarity Batesian mimics:

$$
\ell_{\text{BCE}}(z_{\text{bin}}, y) = \max(z_{\text{bin}}, 0) - z_{\text{bin}}\,y + \log\!\big(1 + e^{-|z_{\text{bin}}|}\big), \qquad p_t = \exp\!\big(-\ell_{\text{BCE}}(z_{\text{bin}}, y)\big)
$$

$$
\mathcal{L}_{\text{bin}}(z_{\text{bin}}, y) = w(y)\,(1 - p_t)^{\gamma}\,\ell_{\text{BCE}}(z_{\text{bin}}, y), \qquad
w(y) = \begin{cases} 2.5 & \text{if } y = 1 \\ 1.0 & \text{if } y = 0 \end{cases}, \quad \gamma = 2.0
$$

### 6.2 Cost-Sensitive Label-Smoothed Species Cross-Entropy ($\mathcal{L}_{\text{sp}}$)

Standard uniform label smoothing ($\varepsilon = 0.10$) [19] distributes $\varepsilon / (K - 1)$ across all $1{,}783$ non-target species. Because $1{,}499 / 1{,}784 = 84.02\%$ of species are harmless, uniform smoothing on a **deadly venomous ground-truth specimen ($y_{\text{sp}} \in \mathcal{V}$)** would assign **$84.07\%$ of the smoothing mass ($\approx 0.0841$ probability)** onto **harmless classes**—actively training the species head to leak ~8.4% venomous probability into harmless predictions!

`ClinicalDualHeadLoss._cost_sensitive_species_ce` eliminates this flaw via an asymmetric taxonomic affinity matrix $A(y_{\text{sp}}, k)$ (`model.py` lines 212–225):

$$
A(y_{\text{sp}}, k) = \begin{cases}
0 & \text{if } k = y_{\text{sp}} \\
0.6 \cdot \mathbb{1}[k \in \mathcal{V}] & \text{if } y_{\text{sp}} \in \mathcal{V} \text{ and } k \neq y_{\text{sp}} \quad (\textbf{exact } 0.0 \textbf{ mass on all } 1{,}499 \textbf{ harmless species}) \\
0.8 \cdot \mathbb{1}[k \in \mathcal{H}] + 0.6 \cdot \mathbb{1}[k \in \mathcal{V}] & \text{if } y_{\text{sp}} \in \mathcal{H} \text{ and } k \neq y_{\text{sp}}
\end{cases}
$$

Row-normalizing $\hat{A}(y_{\text{sp}}, k) = A(y_{\text{sp}}, k) \big/ \sum_{j=0}^{K-1} A(y_{\text{sp}}, j)$ yields target distribution $\tilde{q}_k(y_{\text{sp}}) = (1 - \varepsilon)\mathbb{1}[k = y_{\text{sp}}] + \varepsilon\,\hat{A}(y_{\text{sp}}, k)$ with $\varepsilon = 0.10$:

$$
\mathcal{L}_{\text{sp}}(\mathbf{z}_{\text{sp}}, y_{\text{sp}}) = -\sum_{k=0}^{1783} \tilde{q}_k(y_{\text{sp}}) \log \frac{\exp(z_{\text{sp},k})}{\sum_{j=0}^{1783} \exp(z_{\text{sp},j})}
$$

Thus, when the true snake is venomous ($y_{\text{sp}} \in \mathcal{V}$), $100\%$ of the probability mass ($(1-\varepsilon) + \varepsilon = 1.0$) remains strictly inside the venomous subset $\mathcal{V}$, preventing intra-venomous regularization from ever eroding venomous recall.

### 6.3 Stop-Gradient Cross-Head Consistency Loss ($\mathcal{L}_{\text{cons}}$)

Let $p_{\text{agg}} = \text{clip}\!\left(\sum_{k \in \mathcal{V}} \text{softmax}(\mathbf{z}_{\text{sp}})_k,\, 10^{-6},\, 1 - 10^{-6}\right)$ denote the total venomous probability implied by the 1,784-species head. To align the binary toxicity head with fine-grained taxonomic evidence without allowing noisy early binary gradients to collapse 1,784-way species separation, `model.py` detaches $p_{\text{agg}}$ via stop-gradient operator $\text{sg}(\cdot)$ (`.detach()`):

$$
\mathcal{L}_{\text{cons}}(z_{\text{bin}}, \mathbf{z}_{\text{sp}}) = \ell_{\text{BCE}}\!\Big(z_{\text{bin}},\, \text{sg}(p_{\text{agg}})\Big)
$$

In controlled ablation (`H2`: `Exp 5` vs. `Exp 4` on identical `ConvNeXt-V2-Tiny` + YOLO crops), introducing `GAP ⊕ Safe-GeM` + `ClinicalDualHeadLoss` delivered the single largest architectural jump in the study: **`+0.0797` PR-AUC** (`0.7860 → 0.8657`) and **`-104.34` Cost/1k** (`392.93 → 288.59`, $p = 0.0020$).

---

## 7. Three-Stage Progressive Training & Optimization Protocol

### 7.1 Hardware, Mixed Precision & Multiprocessing Determinism (`train.py`)

All 9 training runs were executed on a single **NVIDIA GeForce RTX 5070 (`12 GB` GDDR7 VRAM, Blackwell `sm_120`)** under **PyTorch `2.11.0+cu128`** (`checkpoints/*/manifest.json`), `torch.set_float32_matmul_precision("high")`, `cudnn.benchmark = True`, deterministic seeding (`SEED = 42`), and native **`bfloat16`** autocast on forward/backward activations paired with forced `float32` pooling (`SafeGeM`) and `float32` loss computation. To prevent OpenCV thread contention deadlocks inside Windows `spawn` DataLoader workers (`NUM_WORKERS = 4`, `PIN_MEMORY = True`, `PERSISTENT_WORKERS = True`), `worker_init_fn` locks `cv2.setNumThreads(0)` and `cv2.ocl.setUseOpenCL(False)` in every worker process.

### 7.2 Three-Stage Curriculum, Layer-Wise LR Decay & EMA

Training progresses through three structured phases (**Algorithm 1**, **Fig. M3A**):

1. **Stage 1 — Frozen-Backbone Head Warmup (`1–2` epochs):** `set_backbone_frozen(model, True)` freezes all pretrained `backbone` parameters and sets `model.backbone.eval()` (preserving pretrained normalization statistics) while training randomly initialized head parameters at `head_lr` (`backbone_lr = 0.0`). Immediately after warmup, the backbone is unfrozen and Exponential Moving Average weights are synchronized (`ema.set(model)`), preventing initial random-head gradient spikes from distorting pretrained ImageNet-21k/22k filters.
2. **Stage 2 — Full `224 × 224` Fine-Tuning (`12–16` epochs):** Optimizes all layers via decoupled **`AdamW`** ($\beta_1 = 0.9, \beta_2 = 0.999$, `weight_decay = 1e-2` on $\ge 2\text{D}$ kernel tensors; **exact `0.0` weight decay** on biases, 1D tensors, Normalization layers, and `ConvNeXt-V2` `GRN` parameters) [20] with **Layer-Wise Learning Rate Decay (`LLRD = 0.85`)** across 4 depth tiers ($\eta_{\text{layer}} = \eta_{\text{backbone}} \cdot 0.85^{d}$, $d \in \{0, 1, 2, 3\}$ from deepest stage to stem), global gradient norm clipping (`max_norm = 1.0`), `5%` linear warmup followed by cosine decay to $0.01\,\eta_{\max}$, and **`ModelEmaV3(decay=0.9992, use_warmup=True, warmup_power=0.75)`** [26]. Checkpoints (`best.pt`) are selected strictly by peak **Validation PR-AUC** (`EARLY_STOP_PATIENCE = 5`).
3. **Stage 3 — `384 × 384` High-Resolution Polish (`4` epochs, `Exp 6b` & `Exp 7b`):** Initializes from Stage-2 EMA `best.pt` (`init_from`), activates activation gradient checkpointing (`grad_ckpt = True`) + micro-batch gradient accumulation (`8 × 8 = 64` for `ConvNeXt-V2-Base`; `12 × 6 = 72` for `EfficientNetV2-M`) to fit within `~10.2–10.5 GB` VRAM, switches to `light_aug = True`, and fine-tunes at reduced learning rates (`1.0e-5 / 5.0e-5` and `1.5e-5 / 6.0e-5`).

```text
====================================================================================================
Algorithm 1: Three-Stage Progressive Multi-Task Pure-CNN Training (train.py)
====================================================================================================
Input:  Verified splits D_train (132,124), D_val (22,021); YOLO box lookup B; WHO mask m_V in {0,1}^1784;
        Experiment config C = {arch, dual_head, use_crops, use_sampler, img_size, bs, accum, W_ep, E_max,
                               lr_b, lr_h, grad_ckpt, light_aug, init_from}.
Output: Validation-selected EMA checkpoint best.pt and epoch telemetry history.csv.

 1: Initialize model M, normalization (mu, sigma) <- create_model(C.arch, K=1784, C.dual_head, C.grad_ckpt)
 2: if C.init_from is defined then                         // Stage-3 384x384 high-resolution polish
 3:     Load Stage-2 EMA weights from checkpoints/{C.init_from}/best.pt into M
 4: end if
 5: Initialize EMA shadow model M_ema <- ModelEmaV3(M, decay=0.9992, warmup_power=0.75)
 6: Criterion L <- ClinicalDualHeadLoss(m_V) if C.dual_head else StandardBinaryLoss()   // forced float32
 7: Build DataLoader_train with 20x-capped w(s) = min(1/sqrt(N_s), 20*w_min) if C.use_sampler else Shuffle
 8:
 9: if C.W_ep > 0 then                                      // Stage 1: Frozen-backbone head warmup
10:     Freeze M.backbone (requires_grad=False, eval mode); opt_w <- AdamW(heads, lr=C.lr_h)
11:     for ep = 1 to C.W_ep do TrainOneEpoch(M, None, DataLoader_train, L, opt_w, C.accum)
12:     Unfreeze M.backbone; synchronize M_ema.set(M)
13: end if
14:
15: Group parameters with LLRD = 0.85^d (d in {0..3}) & zero weight decay on {1D, bias, norm, grn}
16: opt <- AdamW(param_groups); sched <- CosineWithLinearWarmup(opt, warmup=5%, floor=0.01)
17: best_pr_auc <- -inf; no_improve <- 0
18:
19: for epoch = 1 to C.E_max do                             // Stage 2 (224px) or Stage 3 (384px)
20:     for step, (x, y_bin, y_sp) in DataLoader_train do
21:         with autocast(cuda, bfloat16): out <- M(x)      // SafeGeM runs in guarded float32
22:         loss <- L(out, y_bin, y_sp) / C.accum           // Loss runs in guarded float32
23:         loss.backward()
24:         if step mod C.accum == 0 or step == N_batches then
25:             clip_grad_norm_(M.parameters(), max_norm=1.0)
26:             opt.step(); opt.zero_grad(); sched.step(); M_ema.update(M)
27:         end if
28:     end for
29:     val_metrics <- EvaluateValidation(M_ema, DataLoader_val, L, m_V)
30:     if val_metrics.val_pr_auc > best_pr_auc then
31:         best_pr_auc <- val_metrics.val_pr_auc; no_improve <- 0
32:         Save {M.state_dict, M_ema.state_dict, C, mu, sigma, val_metrics} -> best.pt
33:     else
34:         no_improve <- no_improve + 1
35:         if no_improve >= 5 then break                   // Early stopping on Val PR-AUC
36:     end if
37: end for
38: return best.pt, history.csv
====================================================================================================
```

### 7.3 Complete 9-Run Hyperparameter & Convergence Audit

**Table 4** reports the exact training configuration and observed convergence metrics extracted directly from all nine `checkpoints/*/manifest.json` and `checkpoints/*/history.csv` logs (**Fig. 1**).

**Table 4 — Complete 9-Run Hyperparameter & Validation Convergence Audit (`checkpoints/*/manifest.json`, `history.csv`)**

| Run ID | Img Size | Batch (`bs×acc`) | Warm + Ep (Done) | Backbone / Head LR | Best Ep (`best.pt`) | Best Ep Train / Val Loss | Final Ep Train / Val Loss | Peak Val PR-AUC | Peak Val SpTop-1 | Mean s/Ep |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp1_custom_cnn` | `224` | `64×1` | `0 + 15 (15)` | `1.0e-3` / `1.0e-3` | Ep 15 | `0.4231` / `0.4352` | `0.4231` / `0.4352` | `0.3685` | — | 242.8 s |
| `exp2_resnet50` | `224` | `64×1` | `1 + 12 (12)` | `1.0e-4` / `1.0e-3` | Ep 9 | `0.2209` / `0.3723` | `0.2079` / `0.3830` | `0.6481` | — | 257.8 s |
| `exp3_convnextv2_tiny_raw` | `224` | `64×1` | `1 + 12 (12)` | `5.0e-5` / `5.0e-4` | Ep 8 | `0.1534` / `0.3210` | `0.1211` / `0.3695` | `0.7836` | — | 536.4 s |
| `exp4_convnextv2_tiny_crop` | `224` | `64×1` | `1 + 12 (12)` | `5.0e-5` / `5.0e-4` | Ep 11 | `0.1177` / `0.3698` | `0.1153` / `0.3744` | `0.7896` | — | 532.1 s |
| `exp5_convnextv2_tiny_dual` | `224` | `64×1` | `2 + 16 (16)` | `5.0e-5` / `3.0e-4` | Ep 16 | `1.0958` / `2.3909` | `1.0958` / `2.3909` | `0.8609` | `46.09%` | 520.2 s |
| `exp6_convnextv2_base_224` | `224` | `32×2` | `2 + 16 (12*)` | `4.0e-5` / `3.0e-4` | Ep 7 | `1.0317` / `2.1484` | `0.8700` / `2.2054` | `0.8926` | `51.42%` | 1,204.8 s |
| **`exp6_convnextv2_base_384`** | **`384`** | **`8×8`** | **`0 + 4 (4)`** | **`1.0e-5` / `5.0e-5`** | **Ep 2** | **`0.9075` / `1.9271`** | `0.8731` / `1.9478` | **`0.9257`** | **`57.89%`** | 3,935.5 s |
| `exp7_effnetv2_m_224` | `224` | `32×2` | `2 + 16 (16)` | `6.0e-5` / `3.0e-4` | Ep 15 | `0.9434` / `2.6807` | `0.9435` / `2.6798` | `0.8361` | `41.57%` | 586.9 s |
| **`exp7_effnetv2_m_384`** | **`384`** | **`12×6`** | **`0 + 4 (4)`** | **`1.5e-5` / `6.0e-5`** | **Ep 1** | **`1.1531` / `2.2405`** | `0.9802` / `2.3533` | **`0.8882`** | **`50.64%`** | 2,698.8 s |

*\*Note: `exp6_convnextv2_base_224` triggered early stopping cleanly at Epoch 12 (`5` epochs after its Epoch 7 PR-AUC peak of `0.89255`). In dual-head runs (`Exp 5–7`), validation loss reflects natural long-tail evaluation plus the $\varepsilon = 0.10$ 1,784-class smoothing entropy floor, whereas Stage-3 `384×384` polish reduced validation loss substantially (`2.1484 → 1.9271` on `ConvNeXt-V2-Base`; `2.6807 → 2.2405` on `EfficientNetV2-M`).*

![Three-Stage Progressive Training Curriculum and 4-Mode Serving Flow](results/figures/meth_fig3_training_and_4mode_inference.png)

![6-Panel Train/Val Loss and Validation Convergence Curves Across All 9 Runs](results/figures/fig1_learning_curves.png)

---

## 8. Post-Hoc Ensembling, Dual-Head Platt Calibration, Bayesian Country Prior & Multi-Angle Pooling

Every post-hoc fusion weight, calibration parameter, geographic scaling coefficient, and decision cutoff in `release/calibration_params.json` is fit **strictly on the Validation split (`22,021` images / `12,254` sightings)** (`evaluate.py`) and frozen prior to evaluating the Blind Test split.

### 8.1 4-View GPU Test-Time Augmentation & `80/20` Logit Fusion

For each `384 × 384` input crop $I$, `forward_with_tta` (`evaluate.py`, `predict.py`) averages binary and 1,784-species logits across $V = 4$ deterministic views: (1) original crop, (2) horizontal flip, (3) $90\%$ central zoom ($5\%$ symmetric border trim bilinearly upsampled back to $384 \times 384$), and (4) $90\%$ central zoom + horizontal flip. Sweeping ensemble convex combinations $w_6 \in [0.50, 0.90]$ (`17` grid points) on Validation PR-AUC selected **$w_6 = 0.80$ (`ConvNeXt-V2-Base`)** and **$w_7 = 0.20$ (`EfficientNetV2-M`)**:

$$
z_{\text{bin}}^{\text{ens}} = 0.80\,z_{\text{bin}}^{(6)} + 0.20\,z_{\text{bin}}^{(7)}, \qquad
\mathbf{z}_{\text{sp}}^{\text{ens}} = 0.80\,\mathbf{z}_{\text{sp}}^{(6)} + 0.20\,\mathbf{z}_{\text{sp}}^{(7)}
$$

### 8.2 Dirichlet-Smoothed 209-Country Bayesian Geographic Prior (`VenoScan-Geo`)

Visual appearance alone cannot always separate allopatric lookalikes across continents [22]. Let $N_{s,c}$ count occurrences of species $s \in \{0,\dots,1783\}$ in valid ISO-2 country $c \in \mathcal{C}$ ($|\mathcal{C}| = 209$, after excluding `"UNKNOWN"`, `"NAN"`, `"NONE"`, `""`) **strictly within `train.csv`**, with empirical country marginal $P(c) = \frac{\sum_{s'} N_{s',c}}{\sum_{s',c'} N_{s',c'}}$ and $N_s = \sum_{c'} N_{s,c'}$. Applying hierarchical Dirichlet-multinomial smoothing with concentration $\alpha = 2.0$ (`build_country_log_priors` in `evaluate.py`) yields conditional likelihood:

$$
P(c \mid s) = \frac{N_{s,c} + \alpha\,P(c)}{N_s + \alpha}, \qquad \alpha = 2.0
$$

Applying Bayes' rule in log-odds space under uniform prior adjustment scales the log-likelihood vector by $\beta \ge 0$ (`apply_country_prior_to_logits`; validation grid search over $\beta \in \{0.0, 0.25, 0.50, 0.75, 1.0, 1.25, 1.50\}$ selected **$\beta = 0.75$**):

$$
\mathbf{s}_{\text{adj}}(c) = \begin{cases}
\mathbf{z}_{\text{sp}}^{\text{ens}} + \beta \log \max\!\big(10^{-8},\, P(c \mid \cdot)\big) & \text{if } c \in \mathcal{C} \quad (\beta = 0.75) \\
\mathbf{z}_{\text{sp}}^{\text{ens}} & \text{if } c = \varnothing \text{ or } c \notin \mathcal{C}
\end{cases}
$$

Notice why hierarchical smoothing $\alpha P(c)$ is essential: zero-count pairs ($N_{s,c} = 0$) receive bounded floor probability $\frac{2.0 P(c)}{N_s + 2.0} > 0$ rather than $-\infty$ log-odds, so novel range extensions or under-sampled tropical borders are down-weighted gracefully rather than zeroed out catastrophically.

### 8.3 Three-Parameter Dual-Head Platt Calibration & Emergent Taxonomic Reliance

Deep neural networks trained with focal weighting and species oversampling exhibit systematic confidence distortion [17]. For single-head baselines (`Exp 1–4`), 2-parameter Platt scaling [16] fits $\hat{p}_{\text{cal}} = \sigma(a\,z_{\text{bin}} + b)$ via bounded `L-BFGS-B` ($a \in [0.05, 10], b \in [-6, 6]$) minimizing Validation NLL.

For dual-head models and ensembles, `fit_dual_head_calibrator` (`evaluate.py`) fuses the direct binary logit $z_{\text{bin}}$ with the safe log-odds of the species-aggregated venomous mass $p_{\text{agg}} = \sum_{k \in \mathcal{V}} \text{softmax}(\mathbf{s}_{\text{adj}})_k$ via a **3-parameter logistic calibrator** ($w_{\text{bin}}, w_{\text{agg}} \in [0, 10]$, $b \in [-6, 6]$):

$$
\text{logit}(p_{\text{agg}}) = \log \frac{\text{clip}(p_{\text{agg}},\, 10^{-6},\, 1 - 10^{-6})}{1 - \text{clip}(p_{\text{agg}},\, 10^{-6},\, 1 - 10^{-6})}, \qquad
\hat{p}_{\text{cal}} = \sigma\!\Big(w_{\text{bin}}\,z_{\text{bin}}^{\text{ens}} + w_{\text{agg}}\,\text{logit}(p_{\text{agg}}) + b\Big)
$$

Inspecting the validation-learned parameters in `calibration_params.json` (**Table 5**, **Fig. 15B**) reveals an emergent phenomenon: the **Taxonomic Reliance Ratio ($w_{\text{agg}} / w_{\text{bin}}$)** rises monotonically from **`2.69×`** (`Exp 5` Tiny 224) $\to$ **`3.09×`** (`Exp 6a` Base 224) $\to$ **`4.64×`** (`Exp 6b` Base 384) $\to$ **`6.89×`** (**Modes 1–2 `VenoScan`**) $\to$ **`18.79×`** (**Modes 3–4 `VenoScan-Geo`**). As spatial resolution, ensemble diversity, and 209-country priors sharpen 1,784-species identification, maximum-likelihood calibration automatically trusts taxonomic aggregation more heavily while retaining $w_{\text{bin}} > 0$ as a morphological fallback anchor. Simultaneously, blind-test ECE drops **`5.67×`** (`0.0289` uncalibrated visual fusion $\to$ `0.0059` Mode 1 $\to$ **`0.0051`** Mode 3, **Fig. 4A**), and validation-frozen thresholds ($\tau^* \in \{0.255, 0.280, 0.280, 0.290\}$) align tightly around $\tau_{\text{Bayes}} = 2/7 \approx 0.2857$ (**Fig. 4B**).

**Table 5 — Validation-Frozen Single-Head & Dual-Head Platt Calibration Parameters (`results/calibration_params.json`)**

| Model / Deployment Mode | Form | $a$ or $w_{\text{bin}}$ | $w_{\text{agg}}$ | Intercept $b$ | Reliance ($w_{\text{agg}} / w_{\text{bin}}$) | Frozen $\tau^*$ | Test ECE ↓ | Test Brier ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Exp 1`: Custom 5-Block CNN | 2-Param | `0.8751` | — | `-0.2219` | — | `0.280` | `0.0121` | `0.1341` |
| `Exp 2`: ResNet-50 (Baseline) | 2-Param | `0.5378` | — | `-0.4786` | — | `0.285` | `0.0081` | `0.0995` |
| `Exp 3`: ConvNeXt-V2-Tiny (Raw) | 2-Param | `0.4874` | — | `-0.3470` | — | `0.330` | `0.0083` | `0.0790` |
| `Exp 4`: ConvNeXt-V2-Tiny (YOLO) | 2-Param | `0.3901` | — | `-0.3849` | — | `0.295` | `0.0101` | `0.0765` |
| `Exp 5`: ConvNeXt-V2-Tiny (`224`) | 3-Param | `0.2872` | `0.7739` | `-0.2623` | **`2.69×`** | `0.270` | `0.0054` | `0.0592` |
| `Exp 6a`: ConvNeXt-V2-Base (`224`) | 3-Param | `0.2629` | `0.8125` | `-0.2950` | **`3.09×`** | `0.255` | `0.0055` | `0.0500` |
| `Exp 7a`: EfficientNetV2-M (`224`) | 3-Param | `0.2091` | `0.8141` | `-0.3819` | `3.89×` | `0.265` | `0.0084` | `0.0655` |
| `Exp 6b`: ConvNeXt-V2-Base (`384+TTA`) | 3-Param | `0.2112` | `0.9791` | `-0.2165` | **`4.64×`** | `0.295` | `0.0056` | `0.0394` |
| `Exp 7b`: EfficientNetV2-M (`384+TTA`) | 3-Param | `0.1905` | `1.0093` | `-0.4446` | `5.30×` | `0.260` | `0.0074` | `0.0484` |
| **Mode 1: VenoScan Base** *(Single-Photo)* | 3-Param | `0.1589` | `1.0954` | `-0.2619` | **`6.89×`** | `0.255` | `0.0059` | `0.0382` |
| **Mode 2: VenoScan + Multi-Angle** | 3-Param + Pool | `0.1589` | `1.0954` | `-0.2619` | **`6.89×`** | `0.280` | `0.0135` | `0.0335` |
| **Mode 3: VenoScan-Geo** *(Single-Photo)* | 3-Param + Prior | `0.0584` | `1.0978` | `-0.3298` | **`18.79×`** | `0.280` | **`0.0051`** | `0.0273` |
| **Mode 4: VenoScan-Geo + Multi-Angle** | 3-Param + Prior + Pool | `0.0584` | `1.0978` | `-0.3298` | **`18.79×`** | `0.290` | `0.0113` | **`0.0226`** |

### 8.4 Dual-Space Multi-Angle Observation Pooling (`compute_obs_level_eval`, `predict.py`)

When an encounter provides $M \ge 2$ angles $\{I_1, \dots, I_M\}$ of the same snake (**Modes 2 & 4**), VenoScan intentionally pools binary risk and 1,784-species predictions in **two distinct mathematical spaces** (**Algorithm 2**, **Fig. M3B**):

$$
\hat{p}_{\text{obs}} = \frac{1}{M}\sum_{m=1}^{M} \hat{p}_{\text{cal}}^{(m)} \quad (\text{Bounded Probability Space}), \qquad
\mathbf{z}_{\text{sp}}^{\text{obs}} = \frac{1}{M}\sum_{m=1}^{M} \mathbf{z}_{\text{sp}}^{\text{ens},(m)} + \beta\,\log P(c \mid \cdot) \quad (\text{Logit Space})
$$

* **Why Probability Space for Envenomation Risk:** If one of $M$ photos is severely motion-blurred or shows only coiled tail scales, its raw logit can take an extreme negative value (e.g., $z \approx -8$). Averaging unbounded logits allows a single poor angle to override $M - 1$ clear views of a venomous head, whereas averaging bounded calibrated probabilities $\hat{p}_{\text{cal}}^{(m)} \in [0, 1]$ bounds single-frame influence to at most $1/M$.
* **Why Logit Space for 1,784-Species Identification:** Averaging log-potentials across $M$ views is equivalent to taking the normalized geometric mean of per-angle class likelihoods ($\hat{P}_{\text{obs}}(s) \propto [\prod_{m=1}^M P_m(s)]^{1/M} \cdot P(c \mid s)^\beta$), requiring candidate species to be compatible with dorsal patterning in view 1 *and* head scalation in view 2 while applying the encounter-level country log-prior consistently once.

```text
====================================================================================================
Algorithm 2: End-to-End 4-Mode Clinical Inference & Dual-Space Multi-Angle Triage (predict.py)
====================================================================================================
Input:  RGB images {I_1, ..., I_M} (1 <= M <= 6) of one encounter; optional ISO-2 country c;
        flags force_full_frame, bypass_gate, use_tta; frozen release bundle {M_6, M_7, YOLO,
        calibration_params.json, country_priors.npz, species_map.json}.
Output: Calibrated risk_pct, binary verdict, Top-5 enriched species, per-angle 4-step visuals + LayerCAM.

 1: EXIF-transpose & validate RGB dimensions (>= 16x16) for each I_m
 2: use_geo <- (c != None) and (upper(c) in C_209)
 3: prior_vec <- log_priors[upper(c)] if use_geo else 0^1784
 4: cal_block <- country_prior if use_geo else visual_only
 5:
 6: if not force_full_frame then                            // Stage 1: PIL RGB YOLO + Safety Gate
 7:     for m = 1 to M do D_m <- DetectAndCrop_PIL512(YOLO, I_m, conf_use=0.20, margin=0.15)
 8:     if all(D_m.status == "non_snake_warning") and not bypass_gate then
 9:         return SafetyGateWarning("NO SNAKE DETECTED", override_available=True)
10:     end if
11: else
12:     for m = 1 to M do D_m <- FullFrame(I_m)
13: end if
14:
15: for m = 1 to M do                                       // Stage 2 & 3: 80/20 Ensemble + Platt
16:     (b_6, s_6) <- ForwardTTA(M_6, Normalize_IN(D_m.crop), use_tta)
17:     (b_7, s_7) <- ForwardTTA(M_7, Normalize_05(D_m.crop), use_tta)
18:     b_ens <- 0.80 * b_6 + 0.20 * b_7;   s_ens <- 0.80 * s_6 + 0.20 * s_7
19:     s_adj^(m) <- s_ens + 0.75 * prior_vec if use_geo else s_ens
20:     p_agg^(m) <- sum_{k in V} softmax(s_adj^(m))_k
21:     p_cal^(m) <- sigmoid(cal_block.w_bin * b_ens + cal_block.w_agg * safe_logit(p_agg^(m)) + cal_block.b)
22: end for
23:
24: p_final <- (1 / M) * sum_{m=1}^M p_cal^(m)              // Probability-space risk pooling
25: tau_star <- cal_block.tau_obs if M > 1 else cal_block.tau_image   // Select Mode 1, 2, 3, or 4 cutoff
26: verdict <- "VENOMOUS" if p_final >= tau_star else "HARMLESS"
27:
28: z_sp_obs <- (1 / M) * sum_{m=1}^M s_adj^(m)             // Logit-space species pooling
29: p_sp_obs <- softmax(z_sp_obs);   top5 <- EnrichSpeciesKB(argsort(-p_sp_obs)[:5])
30:
31: cam_sign <- +1.0 if verdict == "VENOMOUS" else -1.0     // Stage 4: Verdict-Signed LayerCAM
32: for m = 1 to M do H_m <- SignedDualLayerCAM(M_6, M_7, D_m.crop, sign=cam_sign)
33: return {verdict, p_final, tau_star, top5, D_1..M, H_1..M}
====================================================================================================
```

![Visual and Geo Platt Reliability Diagram and Bayes-Optimal Clinical Threshold Sweep](results/figures/fig4_calibration_and_threshold.png)

![Multi-Angle Observation Scaling and Dual-Head Platt Calibration Mechanism](results/figures/fig15_multi_angle_and_platt_mechanism.png)

![Predicted Calibrated Risk-Score Separation Across Baseline, Single-Photo and Multi-Angle Modes](results/figures/fig8_probability_histograms.png)

---

## 9. Sink-Free Explainable AI (`Signed Dual-Backbone LayerCAM`)

### 9.1 Forensic Post-Mortem of `ConvNeXt-V2` Stage-4 Corner-Sink Artifacts

Clinicians require faithful visual attribution showing *which anatomical structures* drove a triage decision. During forensic stress-testing, applying standard `Grad-CAM` [23] or `Grad-CAM++` [24] to the terminal `Stage 4` feature map (`stages[-1].blocks[-1]`, $12 \times 12$) of `ConvNeXt-V2-Base` uncovered a severe pathology: on certain confident predictions (`> 99%` ensemble agreement), the heatmap collapsed into a single saturated red pixel at an empty image border corner while the snake body rendered dark purple.

Root-cause inspection identified two interacting mechanisms:

1. **FCMAE + GRN Border Sink Tokens:** Zero-padded `7 × 7` depthwise convolutions combined with Global Response Normalization (`GRN`) in Stage 4 occasionally park high-norm global summary activations in a corner border cell—analogous to register/sink tokens in Vision Transformers.
2. **Higher-Order Gradient Explosion Beneath `SafeGeM(p = 3.0)`:** `Grad-CAM++` computes pixel weights using squared and cubed partial derivatives ($\frac{\partial^2 Y}{\partial A^2}, \frac{\partial^3 Y}{\partial A^3}$). Differentiating through $x^p$ ($p \approx 3$) amplifies that single corner outlier by orders of magnitude; subsequent min–max normalization divides the entire map by the corner spike, compressing true snake activations toward zero.

### 9.2 Mathematical Formulation of Verdict-Signed `65/35` Ensemble `LayerCAM`

`VenoScanEngine._compute_ensemble_cam` (`predict.py`) and `gradcam.py` eliminate corner sinks completely via four architectural design choices:

1. **Sink-Free Intermediate Tap (`24 × 24` Stage 3):** Targets `ConvNeXt-V2-Base` **Stage 3** (`m6.backbone.stages[-2].blocks[-1]`, spatial grid **`24 × 24`**—$4\times$ finer spatial resolution than Stage 4 and prior to Stage-4 corner-sink formation) paired with `EfficientNetV2-M` **`bn2`** (`12 × 12`).
2. **First-Order Element-Wise Spatial Weighting (`LayerCAM`) [25]:** Replaces global channel-averaged or cubed derivatives with positive element-wise gradient–activation products across feature channels $k$:

$$
w_{u,v}^{(k)} = \text{ReLU}\!\left(\frac{\partial (s \cdot z_{\text{bin}})}{\partial A_{u,v}^{(k)}}\right), \qquad
M_{\text{raw}}(u, v) = \text{ReLU}\!\left(\sum_{k=1}^{C} w_{u,v}^{(k)} \, A_{u,v}^{(k)}\right)
$$

3. **Verdict-Signed Logit Targeting (`SignedLogitTarget`):** Backpropagates $s \cdot z_{\text{bin}}$ with $s = +1$ when `verdict == "VENOMOUS"` and **$s = -1$ when `verdict == "HARMLESS"`**. Under standard unsigned CAM ($s = +1$ always), a harmless snake with $z_{\text{bin}} = -6.0$ highlights whichever background twig looks *least* harmless rather than the snake itself; setting $s = -1$ differentiates $-z_{\text{bin}}$, illuminating the rounded colubrid head and smooth scales that actively proved the specimen is **harmless**.
4. **`65/35` Spatial Blending, NaN Guard & Deterministic Hook Cleanup:** After upsampling `LayerCAM` maps $M_6, M_7$ to $384 \times 384$ and sanitizing via `np.nan_to_num(..., nan=0.0, posinf=0.0, neginf=0.0)`, GPU/MPS inference blends both backbones (`0.65` Stage-3 `ConvNeXt-V2` + `0.35` `EfficientNetV2-M` `bn2`; CPU mode uses fast single-pass Stage-3 `ConvNeXt-V2`) and min–max normalizes with flat-map protection:

$$
M_{\text{blend}} = 0.65\,M_6 + 0.35\,M_7, \qquad
M_{\text{ens}} = \begin{cases}
\dfrac{M_{\text{blend}} - \min(M_{\text{blend}})}{\max(M_{\text{blend}}) - \min(M_{\text{blend}})} & \text{if } \max(M_{\text{blend}}) - \min(M_{\text{blend}}) > 10^{-6} \\
\mathbf{0} & \text{otherwise}
\end{cases}
$$

Every `LayerCAM` invocation executes inside a `try ... finally` block calling `cam.activations_and_grads.release()` and `zero_grad(set_to_none=True)`, guaranteeing **zero lingering PyTorch forward/backward hooks** across long-running server sessions (**Fig. 10**, **Fig. 11**).

![6-Column Dual-Backbone and 65/35 Blended Ensemble LayerCAM Comparison](results/figures/fig10_gradcam_raw_vs_crop.png)

![Forensic Error Analysis Grid Paired with Verdict-Signed 65/35 Ensemble LayerCAM](results/figures/fig11_failure_analysis_grid.png)

---

## 10. Evaluation Metrics, Paired Bootstrap Significance & Edge Deployment Engineering

### 10.1 Formal Metric Definitions (`evaluate.py`, `analytics_charts.py`)

Given ground-truth binary labels $y_i \in \{0, 1\}$, species labels $y_i^{\text{sp}} \in \{0, \dots, 1783\}$, calibrated probabilities $\hat{p}_i \in [0, 1]$, validation-frozen threshold $\tau^*$, binary predictions $\hat{y}_i = \mathbb{1}[\hat{p}_i \ge \tau^*]$, and confusion counts $(\text{TP}, \text{FP}, \text{FN}, \text{TN})$ over $N$ test units:

* **Thresholded Classification Metrics:** $\text{Acc} = \frac{\text{TP}+\text{TN}}{N}$, $\text{Precision} = \frac{\text{TP}}{\text{TP}+\text{FP}}$, $\text{Venomous Recall (Sensitivity)} = \frac{\text{TP}}{\text{TP}+\text{FN}}$, $\text{Specificity} = \frac{\text{TN}}{\text{TN}+\text{FP}}$, and $\text{F1} = \frac{2\,\text{TP}}{2\,\text{TP}+\text{FP}+\text{FN}}$.
* **Threshold-Free Ranking Metrics:** Area Under the ROC Curve (**ROC-AUC**) and Precision–Recall Area Under the Curve (**PR-AUC** / Average Precision, primary model-selection criterion due to the `18.38%` positive test prevalence) (**Fig. 2**, **Fig. 3**, **Fig. 9**, **Fig. 12**).
* **Probabilistic Calibration Metrics:** Proper **Brier Score** $\text{Brier} = \frac{1}{N}\sum_{i=1}^N (\hat{p}_i - y_i)^2$ (`0.1341` in `Exp 1` $\to$ **`0.0226`** in **Mode 4**, an `83.1%` reduction) and 15-bin **Expected Calibration Error (ECE)** [17] over equal-width intervals $B_1, \dots, B_{15}$ partitioning $[0, 1]$:

$$
\text{ECE} = \sum_{b=1}^{15} \frac{|B_b|}{N}\,\Big|\,\frac{1}{|B_b|}\sum_{i \in B_b} y_i - \frac{1}{|B_b|}\sum_{i \in B_b} \hat{p}_i\,\Big|
$$

* **1,784-Species Top-$k$ Accuracy ($k \in \{1, 5\}$):** $\text{SpTop-}k = \frac{1}{N}\sum_{i=1}^N \mathbb{1}\big[y_i^{\text{sp}} \in \text{Top-}k(\hat{\mathbf{p}}_i^{\text{sp}})\big]$ (**Fig. 6**).

![Single-Photo and Multi-Angle ROC and Precision-Recall Curves Across Modes 1-4](results/figures/fig2_roc_pr_curves.png)

![Controlled Ablation Staircase Across All 4 VenoScan Modes](results/figures/fig3_ablation_progression.png)

![2x2 Factorial Confusion Matrix Grid Across Modes 1-4](results/figures/fig5_confusion_matrices.png)

![1,784-Species Top-1 and Top-5 Identification Progression Across Modes 1-4](results/figures/fig6_species_identification.png)

![Complete 13-Configuration and 4-Mode Multi-Metric Dashboard](results/figures/fig9_metrics_dashboard.png)

![Head-to-Head Comparison and 2x3 Confusion Matrix Grid Across Single Backbones and Modes 1-4](results/figures/fig12_head_to_head_comparison.png)

### 10.2 `1,000`-Resample Paired Bootstrap Protocol & Exact Hypothesis Tests (`bootstrap_stats.py`)

To prove that metric gains across the ablation ladder are statistically genuine rather than test-sampling noise, `bootstrap_stats.py` executes **$B = 1{,}000$ paired bootstrap resamples** (`seed = 42`) independently at the Single-Photo level ($N = 14{,}117$) and Multi-Angle Sighting level ($N = 7{,}816$). On draw $b \in \{1, \dots, B\}$, an index vector $\mathbf{i}^{(b)} \in \{0, \dots, N-1\}^N$ is sampled uniformly with replacement, and **every competing model is evaluated on the exact same resample $\mathbf{i}^{(b)}$**, preserving per-specimen correlation.

Ninety-five percent confidence intervals are reported via empirical `[2.5, 97.5]` percentiles. For any paired comparison between model $A$ and model $B$ with bootstrap differences $\Delta^{(b)} = \theta_A(\mathbf{i}^{(b)}) - \theta_B(\mathbf{i}^{(b)})$, the exact finite-sample two-sided $p$-value testing $H_0: \theta_A = \theta_B$ (with `+1` continuity correction preventing zero $p$-value overstatement) is:

$$
p_{\text{two-sided}} = \min\!\left(1.0,\; 2 \cdot \min\!\left(\frac{\sum_{b=1}^{B}\mathbb{1}[\Delta^{(b)} \le 0] + 1}{B + 1},\; \frac{\sum_{b=1}^{B}\mathbb{1}[\Delta^{(b)} \ge 0] + 1}{B + 1}\right)\right)
$$

With $B = 1{,}000$, the theoretical floor when **all `1,000 / 1,000` resamples** favor model $A$ with zero reversals is $2 / (1000 + 1) = \mathbf{0.0020}$ (**Table 6**, **Fig. 16**).

**Table 6 — Paired Two-Sided Bootstrap Hypothesis Tests Across All 7 Architectural Milestones (`B = 1,000`, `statistical_significance.csv`)**

| ID | Architectural Hypothesis | Paired Comparison ($A$ vs. $B$) | $\Delta$ PR-AUC | $p$ (PR-AUC) | $\Delta$ Cost / 1k ↓ | $p$ (Cost / 1k) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **H1** | Stage-1 YOLO Cropping | `Exp 4 (YOLO)` vs. `Exp 3 (Raw)` | `+0.0137` | **`0.0040`** | `-9.63` | `0.1938` |
| **H2** | Dual-Head + `Safe-GeM` + `ClinicalDualHeadLoss` | `Exp 5 (Dual-Head)` vs. `Exp 4 (YOLO)` | **`+0.0797`** | **`0.0020`** | **`-104.34`** | **`0.0020`** |
| **H3** | Hero Pure-CNN (`384+TTA`) vs. Baseline | `Exp 6b (CNX2-Base 384)` vs. `Exp 2 (ResNet-50)` | **`+0.2772`** | **`0.0020`** | **`-344.41`** | **`0.0020`** |
| **H4a** | `80/20` Ensemble vs. Hero Backbone | `Mode 1 (VenoScan Base)` vs. `Exp 6b` | `+0.0036` | **`0.0020`** | `-3.90` | `0.1858` |
| **H4b** | `80/20` Ensemble vs. Partner Backbone | `Mode 1 (VenoScan Base)` vs. `Exp 7b` | **`+0.0312`** | **`0.0020`** | **`-47.25`** | **`0.0020`** |
| **H5** | 209-Country Bayesian Prior (Single-Photo) | `Mode 3 (VenoScan-Geo)` vs. `Mode 1 (Base)` | **`+0.0282`** | **`0.0020`** | **`-49.16`** | **`0.0020`** |
| **H6** | 209-Country Bayesian Prior (Multi-Angle) | `Mode 4 (Geo + Multi-Angle)` vs. `Mode 2 (+ Multi-Angle)` | **`+0.0240`** | **`0.0020`** | **`-47.47`** | **`0.0020`** |

![95% Bootstrap CI Forest Plot and Global Regional Geolocation Lift](results/figures/fig16_bootstrap_and_regional_geo_lift.png)

### 10.3 Edge Deployment Engineering: `4.0×` fp16 Compression, 3-Tier KB & Zero-Trace Isolation

To translate research checkpoints into a self-contained clinical workstation (`app.py`, `predict.py`, `export_release.py`, `species_kb.py`) operable offline on standard hospital laptops [26]:

1. **`4.0×` EMA `float16` Weight Quantization (`export_release.py`):** Strips optimizer states and raw non-EMA weights, quantizing floating-point EMA tensors to `float16` (`ConvNeXt-V2-Base`: `705.2 MB → 176.4 MB`; `EfficientNetV2-M`: `451.1 MB → 113.0 MB`; `YOLOv8m-oiv7`: `50.0 MB`; `country_priors.npz`: `0.47 MB`; JSON metadata: `0.33 MB` $\to$ **`340.2 MB` total release bundle**, `3.5×` smaller overall) with **`24 / 24` (`100.0%`)** verified toxicity accuracy on `demo_samples/`.
2. **3-Tier Herpetological Knowledge Base (`species_kb.py`):** Maps all `249` ISO-3166 country codes and enriches every predicted taxon across all `1,784` classes via a deterministic 3-tier cascade (`82` exact species entries in `SPECIES_DB` $\to$ `110+` genera across 10 snake families in `GENUS_DB` $\to$ WHO MIVS clinical fallback) plus dynamic Top-5 observed country ranges ($\exp(\log P(c \mid s)) \ge 0.06$) and direct Wikipedia / Reptile Database links.
3. **Thread-Safe Report Rendering & Zero-Trace Isolation:** `VenoScanEngine` serializes GPU/MPS/CPU inference and `LayerCAM` backward passes via `threading.Lock()`, renders downloadable 2-row clinical PNG triage cards (**Showcase Figure**) using Matplotlib's object-oriented `Figure` + `FigureCanvasAgg` API (zero global `pyplot` state), and confines all library caches (`TORCH_HOME`, `HF_HOME`, `TIMM_CACHE_DIR`, `YOLO_CONFIG_DIR`, `MPLCONFIGDIR`) strictly inside `<repo>/.cache/` (`config.py`).

![VenoScan 2-Row Clinical Triage Report Card Showcase](results/figures/demo_triage_showcase.png)

---

## 11. Complete Methodology Figure & Table Index

### Artwork & Empirical Figures (`results/figures/`)

| Figure File | Resolution / DPI | Generator Script | Methodological Role |
| :--- | :---: | :--- | :--- |
| [`meth_fig1_end_to_end_architecture.png`](results/figures/meth_fig1_end_to_end_architecture.png) | 300 DPI | `generate_methodology_figures.py` | 5-stage end-to-end VenoScan & VenoScan-Geo clinical architecture + 4-mode banner |
| [`meth_fig2_dual_head_topology_and_loss.png`](results/figures/meth_fig2_dual_head_topology_and_loss.png) | 300 DPI | `generate_methodology_figures.py` | Exact tensor flow, float32 `GAP ⊕ Safe-GeM`, dual heads & `ClinicalDualHeadLoss` |
| [`meth_fig3_training_and_4mode_inference.png`](results/figures/meth_fig3_training_and_4mode_inference.png) | 300 DPI | `generate_methodology_figures.py` | 3-stage training curriculum, validation freeze & 4-mode dual-space pooling tree |
| [`fig1_learning_curves.png`](results/figures/fig1_learning_curves.png) | 300 DPI | `evaluate.py` | `2×3` native-scale BCE & multi-task Train/Val loss + 384px polish & Val convergence |
| [`fig2_roc_pr_curves.png`](results/figures/fig2_roc_pr_curves.png) | 300 DPI | `evaluate.py` | Blind-test ROC (with FPR `0.00–0.16` zoom) & PR curves across ablations & Modes 1–4 |
| [`fig3_ablation_progression.png`](results/figures/fig3_ablation_progression.png) | 300 DPI | `evaluate.py` | 13-row discrimination staircase (PR-AUC / ROC-AUC) & clinical cost progression |
| [`fig4_calibration_and_threshold.png`](results/figures/fig4_calibration_and_threshold.png) | 300 DPI | `evaluate.py` | Platt reliability diagram (`5.67×` ECE drop) & Mode 1/3/4 cost sweep vs. $\tau_{\text{Bayes}}$ |
| [`fig5_confusion_matrices.png`](results/figures/fig5_confusion_matrices.png) | 300 DPI | `evaluate.py` | `2×2` factorial confusion matrices across Modes 1–4 on the blind test split |
| [`fig6_species_identification.png`](results/figures/fig6_species_identification.png) | 300 DPI | `evaluate.py` | Auxiliary 1,784-species Top-1 (`58.5% → 76.4%`) & Top-5 (`92.7%`) progression |
| [`fig7_dataset_eda_histograms.png`](results/figures/fig7_dataset_eda_histograms.png) | 300 DPI | `analytics_charts.py` | Class imbalance, 1,784-species long tail, multi-photo density & YOLO BG cut EDA |
| [`fig8_probability_histograms.png`](results/figures/fig8_probability_histograms.png) | 300 DPI | `analytics_charts.py` | Log-density risk-score separation from `ResNet-50` through Modes 1, 2, and 4 |
| [`fig9_metrics_dashboard.png`](results/figures/fig9_metrics_dashboard.png) | 300 DPI | `analytics_charts.py` | Complete 13-configuration Accuracy, Precision, Recall, Specificity, F1 & AUC dashboard |
| [`fig10_gradcam_raw_vs_crop.png`](results/figures/fig10_gradcam_raw_vs_crop.png) | 300 DPI | `gradcam.py` | 6-column explainability comparison featuring `65/35` Blended Ensemble `LayerCAM` |
| [`fig11_failure_analysis_grid.png`](results/figures/fig11_failure_analysis_grid.png) | 300 DPI | `gradcam.py` | Forensic FN & nominal-FP error grid paired with verdict-signed `65/35` `LayerCAM` |
| [`fig12_head_to_head_comparison.png`](results/figures/fig12_head_to_head_comparison.png) | 300 DPI | `analytics_charts.py` | Direct metrics, normalized `FN/1k` & `FP/1k` rates, and `2×3` 6-matrix comparison |
| [`fig13_system_architecture.png`](results/figures/fig13_system_architecture.png) | 300 DPI | `analytics_charts.py` | Concise 5-stage system overview diagram |
| [`fig14_venoscan_4mode_matrix.png`](results/figures/fig14_venoscan_4mode_matrix.png) | 300 DPI | `analytics_charts.py` | `2×2` factorial deployment cost matrix + 95% Paired Bootstrap CI metric bars |
| [`fig15_multi_angle_and_platt_mechanism.png`](results/figures/fig15_multi_angle_and_platt_mechanism.png) | 300 DPI | `analytics_charts.py` | Empirical multi-angle scaling (`1..4+` photos) & `2.69× → 18.79×` Platt reliance shift |
| [`fig16_bootstrap_and_regional_geo_lift.png`](results/figures/fig16_bootstrap_and_regional_geo_lift.png) | 300 DPI | `analytics_charts.py` | 10-milestone 95% Bootstrap CI forest plot & 6-region global geolocation lift |
| [`demo_triage_showcase.png`](results/figures/demo_triage_showcase.png) | 220 DPI | `predict.py` | Production 2-row clinical triage report card output |

### Summary of Methodology Tables & Algorithms

* **Table 1:** Verified 4-Mode Factorial Deployment Matrix (`Section 1.3`)
* **Table 2:** Leakage-Free Dataset Partition & PIL Integrity Audit (`Section 2.3`)
* **Table 3:** Pure-CNN Architectural & Tensor Specification Across All 9 Runs (`Section 5.1`)
* **Table 4:** Complete 9-Run Hyperparameter & Validation Convergence Audit (`Section 7.3`)
* **Table 5:** Validation-Frozen Single-Head & Dual-Head Platt Calibration Parameters (`Section 8.3`)
* **Table 6:** Paired Two-Sided Bootstrap Hypothesis Tests `H1`–`H6` (`Section 10.2`)
* **Algorithm 1:** Three-Stage Progressive Multi-Task Pure-CNN Training (`Section 7.2`)
* **Algorithm 2:** End-to-End 4-Mode Clinical Inference & Dual-Space Multi-Angle Triage (`Section 8.4`)

---

## 12. IEEE References

[1] World Health Organization, *Snakebite Envenoming: A Strategy for Prevention and Control*. Geneva, Switzerland: World Health Organization, 2019.

[2] World Health Organization, *WHO Guidelines for the Production, Control and Regulation of Snake Antivenom Immunoglobulins*, 2nd ed. Geneva, Switzerland: World Health Organization, 2017. (Medically Important Venomous Snakes [MIVS] Global Taxonomy).

[3] I. Bolon *et al.*, "Identifying the snake: First scoping review on practices of communities and healthcare providers confronted with snakebite across the world," *PLOS ONE*, vol. 15, no. 3, Art. no. e0229989, Mar. 2020.

[4] L. Picek, A. M. Durso, R. R. Ruiz de Castañeda, and I. Bolon, "Overview of SnakeCLEF 2023: Snake identification in medically important scenarios," in *Working Notes of CLEF 2023 — Conf. and Labs of the Evaluation Forum (CEUR Workshop Proc.)*, vol. 3497, Thessaloniki, Greece, Sep. 2023, pp. 2171–2182.

[5] L. Picek, M. Šulc, J. Matas, T. S. Jeppesen, J. Heilmann-Clausen, T. Læssøe, and I. Bolon, "Overview of SnakeCLEF 2022: Automated snake species identification on a global scale," in *Working Notes of CLEF 2022 (CEUR Workshop Proc.)*, vol. 3180, Bologna, Italy, Sep. 2022, pp. 2096–2108.

[6] L. Picek, A. M. Durso, I. Bolon, and R. Ruiz de Castañeda, "SnakeCLEF 2023 Dataset: Medium-Size iNaturalist & WHO MIVS Benchmark," LifeCLEF / FGVC10 @ IEEE/CVF CVPR, 2023. [Online]. Available: https://huggingface.co/spaces/BVRA/SnakeCLEF2024

[7] K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, Las Vegas, NV, USA, Jun. 2016, pp. 770–778.

[8] R. Wightman, H. Touvron, and H. Jégou, "ResNet strikes back: An improved training procedure in timm," in *NeurIPS Workshop ImageNet: Past, Present, and Future*, Dec. 2021, arXiv:2110.00476.

[9] Z. Liu, H. Mao, C.-Y. Wu, C. Feichtenhofer, T. Darrell, and S. Xie, "A ConvNet for the 2020s," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, New Orleans, LA, USA, Jun. 2022, pp. 11976–11986.

[10] S. Woo, S. Debnath, R. Hu, X. Chen, Z. Liu, I. S. Kweon, and S. Xie, "ConvNeXt V2: Co-designing and scaling ConvNets with masked autoencoders," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, Vancouver, BC, Canada, Jun. 2023, pp. 16133–16142.

[11] M. Tan and Q. V. Le, "EfficientNetV2: Smaller models and faster training," in *Proc. 38th Int. Conf. Mach. Learn. (ICML)*, vol. 139, Jul. 2021, pp. 10096–10106.

[12] A. Kuznetsova *et al.*, "The Open Images Dataset V4: Unified image classification, object detection, and visual relationship detection at scale," *Int. J. Comput. Vis.*, vol. 128, no. 7, pp. 1956–1981, Jul. 2020. (Extended to Open Images V7).

[13] G. Jocher, A. Chaurasia, and J. Qiu, "Ultralytics YOLOv8 (YOLOv8m-oiv7)," Ultralytics, 2023. [Online]. Available: https://github.com/ultralytics/ultralytics

[14] F. Radenović, G. Tolias, and O. Chum, "Fine-tuning CNN image retrieval with no human annotation," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 41, no. 7, pp. 1655–1668, Jul. 2019.

[15] C. Elkan, "The foundations of cost-sensitive learning," in *Proc. 17th Int. Joint Conf. Artif. Intell. (IJCAI)*, Seattle, WA, USA, Aug. 2001, pp. 973–978.

[16] J. C. Platt, "Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods," in *Advances in Large Margin Classifiers*, A. J. Smola, P. Bartlett, B. Schölkopf, and D. Schuurmans, Eds. Cambridge, MA, USA: MIT Press, 1999, pp. 61–74.

[17] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," in *Proc. 34th Int. Conf. Mach. Learn. (ICML)*, Sydney, NSW, Australia, Aug. 2017, pp. 1321–1330.

[18] T.-Y. Lin, P. Goyal, R. Girshick, K. He, and P. Dollár, "Focal loss for dense object detection," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 42, no. 2, pp. 318–327, Feb. 2020.

[19] C. Szegedy, V. Vanhoucke, S. Ioffe, J. Shlens, and Z. Wojna, "Rethinking the Inception architecture for computer vision," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, Las Vegas, NV, USA, Jun. 2016, pp. 2818–2826.

[20] I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, New Orleans, LA, USA, May 2019.

[21] A. Buslaev, V. I. Iglovikov, E. Khvedchenya, A. Parinov, M. Druzhinin, and A. A. Kalinin, "Albumentations: Fast and flexible image augmentations," *Information*, vol. 11, no. 2, Art. no. 125, Feb. 2020.

[22] O. Mac Aodha, E. Cole, and P. Perona, "Presence-only geographical priors for fine-grained image classification," in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, Seoul, South Korea, Oct. 2019, pp. 9596–9606.

[23] R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, "Grad-CAM: Visual explanations from deep networks via gradient-based localization," in *Proc. IEEE Int. Conf. Comput. Vis. (ICCV)*, Venice, Italy, Oct. 2017, pp. 618–626.

[24] A. Chattopadhyay, A. Sarkar, P. Howlader, and V. N. Balasubramanian, "Grad-CAM++: Generalized gradient-based visual explanations for deep convolutional networks," in *Proc. IEEE Winter Conf. Appl. Comput. Vis. (WACV)*, Lake Tahoe, NV, USA, Mar. 2018, pp. 839–847.

[25] P.-T. Jiang, C.-B. Zhang, Q. Hou, M.-M. Cheng, and Y. Wei, "LayerCAM: Exploring hierarchical class activation maps for localization," *IEEE Trans. Image Process.*, vol. 30, pp. 5875–5888, 2021.

[26] A. M. Qaid, O. A. Ibrahim, M. A. Salah, A. M. Matar, and A. R. Abdellatif, "VenoScan and VenoScan-Geo: Multi-Task Pure-CNN Snake Envenomation Triage and 1,784-Species Identification (v1.0.0)," Built on PyTorch (`torch` 2.11) and PyTorch Image Models (`timm`), Misr Univ. for Science and Technology (MUST), 2026. [Online]. Available: https://github.com/AstaPasta0/VenoScan
