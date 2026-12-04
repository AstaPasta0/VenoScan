# VenoScan — Developer, Collaborator & Full Reproduction Guide

This guide is the complete operational handbook for developers, researchers, and collaborators working with **VenoScan** and **VenoScan-Geo**. It covers repository layout, artifact ownership (Git vs. GitHub Releases vs. local-only files), module-by-module responsibilities, programmatic Python SDK usage, CLI & HTTP API specifications, end-to-end training reproduction from raw SnakeCLEF 2023 archives, verification checks, troubleshooting, and extension points.

> Looking for the peer-reviewed IEEE research methodology monograph, pseudocode algorithms, and literature references (`[1]`–`[26]`)? See [**`METHODOLOGY.md`**](METHODOLOGY.md).  
> Looking for system architecture specs, ablation statistics, and LayerCAM post-mortems? See [**`ARCHITECTURE.md`**](ARCHITECTURE.md).  
> Looking for a 60-second setup and headline benchmark overview? See [**`README.md`**](README.md).

---

## Table of Contents

1. [Repository Layout & Artifact Ownership](#1-repository-layout--artifact-ownership)
2. [Module Dependency Graph & File-by-File Reference](#2-module-dependency-graph--file-by-file-reference)
3. [Cross-Platform Environment Setup & Hardware Matrix](#3-cross-platform-environment-setup--hardware-matrix)
4. [Programmatic Python SDK (`VenoScanEngine`)](#4-programmatic-python-sdk-venoscanengine)
5. [Command-Line Interface Reference (`predict.py`)](#5-command-line-interface-reference-predictpy)
6. [Local Workstation HTTP API Contract (`app.py`)](#6-local-workstation-http-api-contract-apppy)
7. [Full From-Scratch Training & Benchmark Reproduction](#7-full-from-scratch-training--benchmark-reproduction)
8. [Verification & Quality Assurance Checks](#8-verification--quality-assurance-checks)
9. [Troubleshooting & Edge-Case FAQ](#9-troubleshooting--edge-case-faq)
10. [Contributor & Extension Roadmap](#10-contributor--extension-roadmap)

---

## 1. Repository Layout & Artifact Ownership

VenoScan separates lightweight source code and documentation (committed to Git) from heavy pretrained weights (hosted on **GitHub Releases `v1.0.0`**) and local datasets/training artifacts (strictly excluded via `.gitignore`).

| Category | Path(s) | Approx. Size | Distribution Channel |
| :--- | :--- | :---: | :--- |
| **Source Code & Launcher** | `*.py` (16 modules), `Launch_VenoScan.bat`, `requirements.txt` | ~195 KB | Committed to Git (`main`) |
| **Documentation & Legal** | `README.md`, `METHODOLOGY.md`, `ARCHITECTURE.md`, `PROJECT_GUIDE.md`, `LICENSE`, `CITATION.cff` | ~130 KB | Committed to Git (`main`) |
| **Frozen Release Metadata** | `release/species_map.json`, `release/calibration_params.json`, `release/country_priors.npz` | ~0.8 MB | Committed to Git (`main`) |
| **Bundled Blind-Test Demo Pack** | `demo_samples/manifest.json` + `demo_samples/images/*.jpg` (24 single-photo specimens) | 1.85 MB | Committed to Git (`main`) |
| **Publication Figures & Tables** | `results/figures/*.png` (20 PNGs: `fig1`–`fig16`, `meth_fig1`–`meth_fig3` + `demo_triage_showcase.png`), `results/*.{csv,md,tex}` | ~20–26 MB | Committed to Git (`main`) |
| **Pretrained Inference Weights** | `release/venoscan_convnextv2_base_384_fp16.pt`, `release/venoscan_effnetv2_m_384_fp16.pt`, `release/yolov8m-oiv7.pt` | **340.2 MB** | **GitHub Releases `v1.0.0`** (auto-fetched by `download_weights.py`) |
| **Local Runtime Isolation** | `.venv/`, `.cache/` (`torch`, `huggingface`, `timm`, `ultralytics`, `matplotlib`) | ~3.0–5.5 GB | Strictly local (`.gitignore`) |
| **Training Dataset & Checkpoints** | `data/`, `checkpoints/`, `results/preds/` | ~20–25 GB | Strictly local (`.gitignore`; only for retraining) |

---

## 2. Module Dependency Graph & File-by-File Reference

### Module Dependency Flow

Every script imports `config` **first** so portable root paths and local `.cache/` environment variables are initialized before `torch`, `timm`, `ultralytics`, or `matplotlib` touch disk.

```text
config.py  (portable ROOT, .cache/ containment, CUDA/MPS/CPU auto-detect, all constants)
  │
  ├──▶ Data & Localization (Offline Training Prep)
  │      ├── prepare_data.py  ──▶ data/processed/{train,val,test}.csv, species_map.json
  │      └── detect_boxes.py  ──▶ data/processed/crop_boxes.csv
  │
  ├──▶ Core Deep Learning Stack
  │      ├── dataset.py       (SnakeDataset, hue-safe augs, dynamic crops, inverse-sqrt sampler)
  │      └── model.py         (5 pure-CNN architectures, SafeGeM, ClinicalDualHeadLoss)
  │            │
  │            ├──▶ train.py           (9 controlled runs -> checkpoints/<exp>/)
  │            ├──▶ evaluate.py        (4-view TTA, Platt cal, τ*, Geo prior -> fig1–fig6)
  │            │      ├──▶ analytics_charts.py  (EDA, histograms, dashboard, head-to-head, arch & 4-mode charts -> fig7–fig9, fig12–fig16)
  │            │      ├──▶ bootstrap_stats.py   (1,000 paired bootstrap 95% CIs & p-values)
  │            │      └──▶ export_release.py    (fp16 EMA weights, country_priors.npz, demo_samples/)
  │            ├──▶ gradcam.py         (300-DPI 65/35 Blended Ensemble LayerCAM & error grids -> fig10–fig11)
  │            └──▶ generate_methodology_figures.py  (300-DPI IEEE methodology artwork -> meth_fig1–meth_fig3)
  │
  └──▶ Standalone Runtime & Serving Stack (Zero Dataset Needed)
         ├── download_weights.py  (streamed, size-verified GitHub Releases v1.0.0 fetcher)
         ├── species_kb.py        (249 ISO-2 country names + 82 exact species + 110+ genus profiles)
         ├── predict.py           (VenoScanEngine, PIL RGB YOLO, 4-View TTA, Dual LayerCAM, PNG card, CLI)
         └── app.py               (ThreadingHTTPServer workstation, DemoSampler, REST API)
               ▲
               └── Launch_VenoScan.bat  (1-click self-contained Windows setup & launcher)
```

### A. Standalone Inference, Serving & Packaging Modules

| File | Primary Entry Point / Exports | Responsibilities & Implementation Notes |
| :--- | :--- | :--- |
| **`config.py`** | Constants & path globals | Computes `ROOT = Path(__file__).resolve().parent`; creates `.cache/` and sets `YOLO_CONFIG_DIR`, `TORCH_HOME`, `HF_HOME`, `TIMM_CACHE_DIR`, `MPLCONFIGDIR`; auto-selects `DEVICE` (`cuda` → `mps` → `cpu`); honors optional `VENOSCAN_IMAGE_ROOT` override for storing the 15 GB dataset on a secondary drive. |
| **`Launch_VenoScan.bat`** | Double-click / CLI | Pure-ASCII Windows batch launcher. Fast-paths via `.venv\.venoscan_ready` after first run; on fresh PCs detects Python 3.10+, creates `.venv`, installs CUDA `12.8` PyTorch with live `torch.cuda.is_available()` check (falling back cleanly to CUDA `12.4` on older drivers or CPU PyTorch), installs `requirements.txt` with `--no-cache-dir`, verifies all 3 weights exist before launching `app.py`. |
| **`download_weights.py`** | `python download_weights.py` | Fetches missing or truncated weight files from `https://github.com/AstaPasta0/VenoScan/releases/download/v1.0.0` using streamed `urlopen`, atomic `.part` files, and minimum-size guards (`150 / 95 / 40 MB`) so HTML error pages can never overwrite checkpoints. |
| **`species_kb.py`** | `country_name()`, `lookup_species_info()` | Maps all 249 ISO-3166 alpha-2 country codes (`ISO_COUNTRIES`) and enriches every predicted binomial across all 1,784 species via a 3-tier fallback (`SPECIES_DB` → `GENUS_DB` → WHO MIVS universal text) plus Wikipedia and Reptile Database URLs. |
| **`predict.py`** | `VenoScanEngine`, `render_triage_card_bytes()`, CLI `main()` | Loads fp16/fp32 ensemble members, YOLO localizer, `species_map.json`, `calibration_params.json`, and `country_priors.npz` (preferring `release/`, falling back to `checkpoints/`). Runs thread-locked inference (`threading.Lock`), PIL RGB `512px` YOLO cropping, non-snake safety gate, 4-view TTA (or Fast 1-View), Dual-Backbone Signed `LayerCAM` (or fast Stage-3 on CPU), and thread-safe 2-row PNG card rendering via `FigureCanvasAgg`. |
| **`app.py`** | `python app.py`, `DemoSampler`, `make_handler()` | Zero-framework local web workstation on `127.0.0.1` (auto-scans ports `7860–7870`; opens existing tab if already running). `DemoSampler` runs in `full` mode when local `data/processed/test.csv` + images exist, or `pack` mode (`demo_samples/manifest.json`) on collaborator PCs. Serves clean `HTTP 400` JSON errors on bad uploads and caches the last 8 report results in an `OrderedDict` for instant PNG export. |

### B. Training, Evaluation & Research Modules

| File | Primary Entry Point / Exports | Responsibilities & Implementation Notes |
| :--- | :--- | :--- |
| **`prepare_data.py`** | `python prepare_data.py` | 16-thread PIL verification across raw archives, WHO MIVS target join, zero-leakage `StratifiedGroupKFold(n_splits=7)` grouped by `observation_id`, contiguous `species_map.json`, and `dataset_summary.json`. |
| **`detect_boxes.py`** | `python detect_boxes.py` | Resume-safe batched `YOLOv8m-oiv7` inference (`batch_size=64`, `imgsz=512`, 8 loader threads, flushes every `2,048` images) writing `data/processed/crop_boxes.csv`. |
| **`dataset.py`** | `SnakeDataset`, `build_transforms()`, `build_species_sampler()`, `load_box_lookup()`, `worker_init_fn()` | EXIF-safe RGB decoding, on-the-fly RAM cropping (`5–25%` train margin jitter / `15%` eval margin), hue-safe `albumentations` pipelines (`light_aug=True` for `384px` runs), capped `20×` inverse-$\sqrt{N_s}$ sampler, and Windows-safe OpenCV thread locking. |
| **`model.py`** | `create_model()`, `SafeGeM`, `SnakeClassifier`, `CustomScratchCNN`, `BinaryHeadWrapper`, `StandardBinaryLoss`, `ClinicalDualHeadLoss` | Defines all 5 pure-CNN architectures, float32-clamped `SafeGeM`, device-safe `_disable_cuda_amp()` wrapper (works on CUDA, MPS, and CPU), and the 3-term clinical dual-head loss. |
| **`train.py`** | `python train.py --exp <name> [--epochs N] [--resume] [--smoke-test]` | Manages all 9 experiments in `EXPERIMENTS`, frozen-backbone warmup, `LLRD=0.85` `AdamW`, cosine scheduler with 5% linear warmup, `ModelEmaV3(decay=0.9992)`, gradient checkpointing (`384px`), `bf16` autocast, early stopping (`patience=5` on Val PR-AUC), and full resume checkpoints. |
| **`evaluate.py`** | `python evaluate.py [--force]` | Runs/caches validation and blind-test predictions in `results/preds/*.npz` (4-view TTA + full `fp16` species logits on ensemble members), fits Validation-only `80/20` fusion, Platt calibrators, `τ*`, and `β=0.75` country prior; writes `calibration_params.json`, `ablation_table_test.{csv,md,tex}`, `test_predictions_ensemble.csv`, and **Figures 1–6** (`2×3` Train/Val loss & convergence, Single + Multi-Angle ROC/PR, ablation staircase, Visual/Geo reliability + Bayes sweep, `2×2` 4-mode confusion matrices, and 1,784-species progression). |
| **`analytics_charts.py`** | `python analytics_charts.py` | Computes complete confusion-matrix & calibration audit (`full_metrics_report.csv`) and generates **Figures 7, 8, 9, 12, 13, 14, 15, and 16** at `300 DPI` (preserving `fig7_dataset_eda_histograms.png` intact, plus multi-angle risk separation, 13-model dashboard, `2×3` head-to-head comparison, architecture diagram, `2×2` 4-mode matrix, multi-angle/Platt mechanism, and bootstrap forest + regional geo lift). |
| **`gradcam.py`** | `python gradcam.py` | Generates **Figure 10** (6-column comparison: field photo + YOLO box, `384×384` crop, Exp 3 raw baseline, ConvNeXt-V2 Stage-3 LayerCAM, EffNetV2-M `bn2` LayerCAM, and `65/35` Blended Ensemble LayerCAM) and **Figure 11** (Hardest False Negatives vs. Nominal `MIVS = 0` Taxonomic/Non-MIVS Edge Cases paired with Verdict-Signed `65/35` Ensemble LayerCAM and species-keyed badges). |
| **`generate_methodology_figures.py`** | `python generate_methodology_figures.py` | Generates **Methodology Artwork Figures 1–3** (`meth_fig1_end_to_end_architecture.png`, `meth_fig2_dual_head_topology_and_loss.png`, `meth_fig3_training_and_4mode_inference.png`) at `300 DPI` using only stdlib + `matplotlib`. |
| **`bootstrap_stats.py`** | `python bootstrap_stats.py` | Runs `1,000` paired bootstrap resamples on blind test Image (`14,117`) and Observation (`7,816`) predictions; exports `bootstrap_ci_test.csv` and `statistical_significance.{csv,md}`. |
| **`export_release.py`** | `python export_release.py` | Strips training states and quantizes EMA weights to `fp16` (`4.0×` smaller), exports 209-country `country_priors.npz` (`0.47 MB`), copies `species_map.json` / `calibration_params.json` / `yolov8m-oiv7.pt`, and builds the 24-specimen `demo_samples/` pack (`1.85 MB`). |

---

## 3. Cross-Platform Environment Setup & Hardware Matrix

### Hardware & Disk Requirements

| Workflow | Recommended Hardware | Disk Footprint | Expected Speed / Wall Time |
| :--- | :--- | :---: | :--- |
| **Inference — NVIDIA GPU** | Any CUDA GPU (`4 GB+` VRAM; verified on RTX 5070 12 GB) | `~5.2 GB` (`.venv` CUDA + `release/`) | **`~0.38 s`** (4-View TTA + Dual LayerCAM) / `~0.22 s` (Fast 1-View) |
| **Inference — Apple Silicon** | Mac M1 / M2 / M3 / M4 (`MPS` Metal backend) | `~3.2 GB` (`.venv` + `release/`) | `~1.2 – 2.5 s` per photo |
| **Inference — CPU-Only Laptop** | Any x86_64 / ARM64 CPU (`8 GB+` RAM) | `~2.4 GB` (`.venv` CPU + `release/`) | `~2.5 – 4.5 s` (Fast 1-View + Stage-3 LayerCAM default) |
| **Re-running Eval / Charts / Stats** | Any GPU (or CPU with cached `results/preds/*.npz`) | `+2.0 GB` (`results/preds/`) | `~11 s` (`evaluate.py` cached) · `~48 s` (`bootstrap_stats.py`) |
| **Full 9-Run Training Reproduction** | NVIDIA GPU with **`12 GB+` VRAM** (`bf16` recommended) | `~45 GB` during archive extract (`~25 GB` after) | `~15 – 18 hrs` total across all 9 stages |

### Supported Environment Variables

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `VENOSCAN_IMAGE_ROOT` | `<repo>/data/raw/SnakeCLEF2023-medium_size` | Override extracted SnakeCLEF image directory when storing raw images on another drive. |
| `TORCH_HOME` / `HF_HOME` / `TIMM_CACHE_DIR` / `YOLO_CONFIG_DIR` / `MPLCONFIGDIR` | `<repo>/.cache/<lib>` | Set automatically by `config.py` and `Launch_VenoScan.bat` for zero-trace containment. |

---

## 4. Programmatic Python SDK (`VenoScanEngine`)

Developers can embed `VenoScanEngine` directly into custom applications, hospital triage prototypes, Discord/Telegram bots, or batch evaluation scripts without running the web UI:

```python
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

from predict import VenoScanEngine, save_triage_card

# 1. Load models once (auto-selects CUDA -> Apple MPS -> CPU)
engine = VenoScanEngine()

# 2. Load 1–6 EXIF-corrected RGB photos of the SAME snake encounter
photo_paths = [Path("demo_samples/images/ven_01_naja_nivea.jpg")]
rgb_images = [
    np.asarray(ImageOps.exif_transpose(Image.open(p)).convert("RGB"))
    for p in photo_paths
]

# 3. Run clinical triage (pass country_code=None for Visual-Only mode)
result = engine.predict_images(
    rgb_images=rgb_images,
    country_code="ZA",       # Optional ISO-2 country code (e.g., "EG", "US", "IN", "AU", "BR")
    force_full_frame=False,  # True skips YOLO cropping & non-snake safety check
    bypass_gate=False,       # True analyzes even if YOLO flags a non-snake object
    use_tta=None,            # None = auto (4-View TTA on GPU/MPS, Fast 1-View on CPU)
)

# 4. Inspect structured output
if result["rejected_non_snake"]:
    print("Safety Gate:", result["warning"])
else:
    top1 = result["primary_species"]
    print(f"Verdict:  {result['verdict']} ({result['risk_pct']:.2f}% vs cutoff {result['tau_pct']:.1f}%)")
    print(f"Species:  {top1['common_name']} ({top1['species']}) — {top1['prob_pct']:.2f}%")
    print(f"Venom:    {top1['venom_profile']} | Family: {top1['family']}")
    print(f"Latency:  {result['latency_ms']:.1f} ms | Agreement: {result['telemetry']['agreement']}")

    # 5. Export the 2-row clinical PNG triage card (pass photo_idx for multi-angle sets)
    save_triage_card(Path("triage_output.png"), result, photo_idx=0)
```

---

## 5. Command-Line Interface Reference (`predict.py`)

```bash
python predict.py [OPTIONS]
```

| Flag | Arguments | Default | Behavior |
| :--- | :--- | :--- | :--- |
| `--images` | `IMG1 [IMG2 ...]` | `None` | Path(s) to 1–6 photos of the **same snake**. Passing multiple photos automatically activates Observation Mode pooling. |
| `--country` | `ISO2` | `None` | Optional 2-letter country code (e.g., `EG`, `IN`, `BR`, `US`, `AU`) to enable `VenoScan-Geo` (`β = 0.75`). Invalid/unseen codes cleanly fall back to Visual-Only with a warning. |
| `--full-frame` / `--force` | *(flag)* | `False` | Skips `YOLOv8m-oiv7` cropping and the non-snake safety check, passing the full frame directly to `384×384`. |
| `--no-tta` | *(flag)* | `False` | Forces Fast 1-View inference (recommended for high-throughput CPU batch scripts). |
| `--out` | `PATH` | `results/demo_triage_card.png` | Output path for the 2-row clinical PNG triage card. |
| `--demo-random` | *(flag)* | `False` | Samples a random unseen blind-test specimen (uses local `test.csv` if present, otherwise `demo_samples/manifest.json`) and prints ground truth alongside the verdict. |

---

## 6. Local Workstation HTTP API Contract (`app.py`)

`app.py` binds strictly to loopback (`127.0.0.1`), scanning ports `7860–7870`. If a live VenoScan instance already answers `/api/meta` with `{"app": "venoscan"}`, it opens a browser tab to that running server instead of spawning a second instance.

| Method & Endpoint | Request Payload / Params | Success Response (`HTTP 200`) | Error Handling |
| :--- | :--- | :--- | :--- |
| `GET /` | — | Self-contained HTML/CSS/JS workstation (`Cache-Control: no-store`). | — |
| `GET /api/meta` | — | `{ "app": "venoscan", "countries": [{"code":"EG","name":"Egypt"}, ...], "device_label": "...", "default_tta": true, "has_demo_source": true, "demo_source_label": "..." }` | — |
| `POST /api/predict` | `{ "images": ["data:image/jpeg;base64,..."], "country": "EG", "force_full_frame": false, "use_tta": true }` | `{ "report_id", "rejected_non_snake", "warning", "localization", "verdict", "risk_pct", "tau_pct", "mode_label", "n_images", "latency_ms", "telemetry", "top5", "primary_species", "per_photo": [...] }` | `400` invalid JSON, empty images, corrupt base64, or `<16×16` px; `413` payload `> 30 MB`; `500` internal error. |
| `POST /api/demo` | `{ "venomous": 0 \| 1, "force_full_frame": false, "use_tta": true }` | Same schema as `/api/predict` plus `"used_country"` and `"ground_truth"` (single blind-test photo). | `404` if no demo source exists. |
| `GET /api/report_card` | `?id=<report_id>&photo=<0-based-idx>` | `image/png` attachment (`venoscan_triage_report.png`) for the active photo tab (8 most recent reports cached in memory). | `404` if `report_id` expired. |
| `POST /api/shutdown` | `{}` | `{ "ok": true }` — schedules clean `server.shutdown()` after `250 ms`. | — |

---

## 7. Full From-Scratch Training & Benchmark Reproduction

> **Only required if you want to retrain all 9 ablation models from raw images.** End users running inference or testing the 24 bundled blind-test specimens do **not** need the dataset.

### Step 1 — Create Environment & Install CUDA PyTorch
```bash
git clone https://github.com/AstaPasta0/VenoScan.git
cd VenoScan
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate

pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install --no-cache-dir -r requirements.txt
```

Verify GPU readiness before downloading data:
```bash
python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU', '| bf16:', torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)"
```

### Step 2 — Download & Extract Official SnakeCLEF 2023 (`medium_size`)
Place the **5 required official files** into `data/raw/` (from the official [SnakeCLEF 2023 / Hugging Face BVRA hub](https://huggingface.co/spaces/BVRA/SnakeCLEF2024)):
1. `SnakeCLEF2023-train-medium_size.tar.gz` (`~17 GB`)
2. `SnakeCLEF2023-val-medium_size.tar.gz` (`~1.5 GB`)
3. `SnakeCLEF2023-TrainMetadata-iNat.csv` (`154,301` rows — *do not confuse with the smaller optional HerpMapper `-HM.csv` file*)
4. `SnakeCLEF2023-ValMetadata.csv` (`14,117` rows)
5. `venomous_status_list.csv` (`1,784` rows)

Extract both archives inside `data/raw/` (Windows 11 `tar -xf` auto-detects `.tar.gz`/`.tar`/`.zip`):
```bash
cd data/raw
tar -xf SnakeCLEF2023-train-medium_size.tar.gz
tar -xf SnakeCLEF2023-val-medium_size.tar.gz
cd ../..
```

Confirm all 3 CSVs and the extracted `SnakeCLEF2023-medium_size/` image directory exist:
```bash
python -c "import pandas as pd, glob; [print(f, '->', len(pd.read_csv(f)), 'rows') for f in sorted(glob.glob('data/raw/*.csv'))]"
```

### Step 3 — Audit Images, Build Leakage-Free Splits & Localize Snakes
```bash
# 1. Verify all 168,262 JPEGs, join WHO MIVS labels, build zero-leakage train/val/test CSVs (~1 min)
python prepare_data.py

# 2. Run YOLOv8m-oiv7 across all 168,257 unique images (~15 min on RTX 5070; resume-safe)
python detect_boxes.py
```
*(Once `prepare_data.py` confirms `0` corrupt JPEGs and `data/processed/crop_boxes.csv` finishes, you can safely delete the two `.tar.gz` archives to free ~18.5 GB.)*

### Step 4 — Smoke-Test & Train All 9 Controlled Ablation Stages
Run a fast 2-batch smoke test first (~2 minutes total; auto-cleans temporary `_smoke` directories):
```bash
python train.py --exp exp1_custom_cnn --smoke-test
python train.py --exp exp5_convnextv2_tiny_dual --smoke-test
python train.py --exp exp6_convnextv2_base_384 --smoke-test
python train.py --exp exp7_effnetv2_m_384 --smoke-test
```

Run all 4 training batches sequentially (on a 12 GB GPU, keep heavy browser/GPU apps closed during the two `384px` runs which peak at `~10.2–10.5 GB` VRAM, and disable Windows sleep for overnight batches):

```bash
# Batch 1 — Baselines (~1.6 hrs | ~2.5–4.5 GB VRAM)
python train.py --exp exp1_custom_cnn
python train.py --exp exp2_resnet50

# Batch 2 — ConvNeXt-V2-Tiny Ablations (~3.8 hrs | ~5.5–6.0 GB VRAM)
python train.py --exp exp3_convnextv2_tiny_raw
python train.py --exp exp4_convnextv2_tiny_crop
python train.py --exp exp5_convnextv2_tiny_dual

# Batch 3 — Hero Backbone: ConvNeXt-V2-Base 224 -> 384 (~6.5 hrs | ~8.5 -> 10.5 GB VRAM)
python train.py --exp exp6_convnextv2_base_224
python train.py --exp exp6_convnextv2_base_384

# Batch 4 — Partner Backbone: EfficientNetV2-M 224 -> 384 (~5.5 hrs | ~8.0 -> 10.2 GB VRAM)
python train.py --exp exp7_effnetv2_m_224
python train.py --exp exp7_effnetv2_m_384
```

* **Pause & Resume Anytime:** Press `Ctrl+C` during any run; resume cleanly from `last.pt` (restoring model, EMA, EMA update counter, optimizer, scheduler, and `history.csv`) with:
  ```bash
  python train.py --exp exp6_convnextv2_base_224 --resume
  ```
* **Per-Experiment Artifacts (`checkpoints/<exp_name>/`):**
  * `best.pt` — Model + EMA weights at peak Validation PR-AUC, plus `mean`, `std`, `exp_cfg`, and `val_metrics`.
  * `last.pt` — Latest epoch full state for `--resume`.
  * `history.csv` — Per-epoch training/validation metrics table (feeds `fig1_learning_curves.png`).
  * `manifest.json` — Reproducibility receipt written upon completion.

### Step 5 — Evaluate, Generate All 20 PNGs, Verify Statistics & Export Release Bundle
```bash
python evaluate.py                     # Cached .npz inference (+4-view TTA), Val calibration/τ*, CSV/MD/LaTeX tables & fig1–fig6
python analytics_charts.py             # full_metrics_report.csv & fig7–fig9, fig12–fig16 (300 DPI; preserves fig7 if present)
python gradcam.py                      # Sink-free 65/35 Blended Ensemble LayerCAM fig10 & fig11 (300 DPI)
python generate_methodology_figures.py # IEEE methodology & architecture artwork meth_fig1–meth_fig3 (300 DPI)
python bootstrap_stats.py              # 1,000-resample 95% Bootstrap CIs & paired two-sided p-values
python export_release.py               # Compresses EMA weights to fp16 (340.2 MB) & builds demo_samples/ + demo_triage_showcase.png
```
*(Pass `python evaluate.py --force` only if you want to ignore cached `results/preds/*.npz` files and recompute GPU inference from scratch.)*

---

## 8. Verification & Quality Assurance Checks

Run these lightweight checks after making code changes or cloning onto a new machine:

```bash
# 1. Syntax-verify all 16 Python modules
python -m py_compile config.py prepare_data.py detect_boxes.py dataset.py model.py train.py evaluate.py analytics_charts.py gradcam.py generate_methodology_figures.py bootstrap_stats.py export_release.py download_weights.py species_kb.py predict.py app.py

# 2. Verify release weights integrity (auto-downloads if missing)
python download_weights.py

# 3. Run end-to-end CLI triage on a blind-test specimen & generate PNG report card
python predict.py --demo-random

# 4. Verify collaborator offline demo_samples/ mode (works with zero local dataset)
python -c "import config; from app import DemoSampler; config.TEST_CSV = config.ROOT / '__missing__'; s = DemoSampler(); assert s.mode == 'pack' and s.available; imgs, code, gt = s.sample(1); print('Pack OK:', len(imgs), 'photo |', gt)"
```

---

## 9. Troubleshooting & Edge-Case FAQ

* **Windows SmartScreen blocks `Launch_VenoScan.bat` after downloading ZIP:** Windows tags files extracted from browser ZIP downloads with a security marker. Click **More info → Run anyway** once (or clone via `git clone` to bypass SmartScreen completely).
* **Older NVIDIA GPU driver fails CUDA 12.8:** `Launch_VenoScan.bat` tests `torch.cuda.is_available()` immediately after installing `cu128` and automatically switches to `cu124` (or CPU PyTorch) if your driver is older. On Linux, swap `--index-url https://download.pytorch.org/whl/cu124` manually.
* **Slow inference on a CPU-only laptop:** `VenoScanEngine` automatically defaults to **Fast 1-View** (`use_tta=False`) and single-backbone Stage-3 `LayerCAM` on CPU (`~2.5–4.5 s`). Keep **4-View TTA** unchecked in the UI or pass `--no-tta` in CLI.
* **Heavily camouflaged snake triggers "No Snake Detected":** Click **Run Full-Frame Anyway** directly inside the warning banner, check **Force full-frame** before running triage, or pass `--full-frame` on the CLI.
* **Captive / pet-trade snake photographed outside its native continent:** Leave the **Geographic Location** field blank (`Visual-Only Mode`) so regional priors do not suppress non-native species.
* **`Launch_VenoScan.bat` says VenoScan is already running:** `app.py` scans ports `7860–7870` and reuses any live VenoScan server automatically. Click **Shut Down Server** in the browser (or press `Ctrl+C` in the terminal) to restart after code edits.
* **Missing `SnakeCLEF2023-TrainMetadata-iNat.csv` during training reproduction:** Ensure you downloaded `TrainMetadata-iNat.csv` (`154,301` rows matching the `17 GB` archive), not `TrainMetadata-HM.csv` (`13,843` rows for the separate HerpMapper archive).
* **Out-of-Memory (OOM) on `< 12 GB` GPU during `384px` training:** Lower `batch_size` and increase `grad_accum` proportionally inside `train.py`'s `EXPERIMENTS` dict (e.g., `batch_size=4, grad_accum=16` preserves effective batch size `64`).
* **Clean Zero-Trace Uninstall:** Close the server and delete the entire `VenoScan` directory—`.venv/`, `.cache/`, and `release/` live strictly inside the folder, leaving zero global files behind.

---

## 10. Contributor & Extension Roadmap

The codebase is modular so contributors can extend individual components without modifying trained weights:

* **Expanding Curated Clinical Profiles (`species_kb.py`):** Add entries to `SPECIES_DB` using the 4-tuple `(Common Name, Family, Venom Profile, Clinical Note)` or add genera to `GENUS_DB`. No retraining or re-export required.
* **WHO Antivenom Inventory Lookup:** Extend `lookup_species_info()` in `species_kb.py` to accept the selected `country_code` and return regional WHO-recommended monovalent/polyvalent antivenoms for medically important venomous matches.
* **Sub-National / Biome Geographic Priors:** Replace country-level `release/country_priors.npz` with GPS- or biome-conditioned log-priors (e.g., GBIF / IUCN range polygons) for large, ecologically diverse countries (Brazil, India, Australia, United States).
* **Adding a Third Pure-CNN Backbone:** Register a new key in `model.py`'s `arch_map` + `train.py`'s `EXPERIMENTS`, train via `train.py`, and include it in `evaluate.py`'s `ENSEMBLE_EXPS` weight search.
* **Mobile / Offline Edge Export:** Trace `SnakeClassifier` from `release/*.pt` to ONNX / CoreML / ExecuTorch (`FP16`/`INT8`) for offline smartphone triage in rural clinics.
* **Uncertainty-Aware Escalation:** Combine ensemble disagreement (`|p_ConvNeXt - p_EffNet|`, already computed in `result["telemetry"]`) with 1,784-species Shannon entropy to surface an explicit *"Uncertain — Capture a Second Angle or Treat as Venomous"* triage tier.