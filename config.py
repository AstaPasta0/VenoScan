import os
from pathlib import Path

# 100% portable project root (works on any drive, OS, or GitHub clone)
ROOT = Path(__file__).resolve().parent

# Keep ALL library caches strictly inside this folder so deleting the folder leaves zero trace
LOCAL_CACHE_DIR = ROOT / ".cache"
LOCAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("YOLO_CONFIG_DIR", str(LOCAL_CACHE_DIR / "ultralytics"))
os.environ.setdefault("TORCH_HOME", str(LOCAL_CACHE_DIR / "torch"))
os.environ.setdefault("HF_HOME", str(LOCAL_CACHE_DIR / "huggingface"))
os.environ.setdefault("TIMM_CACHE_DIR", str(LOCAL_CACHE_DIR / "timm"))
os.environ.setdefault("MPLCONFIGDIR", str(LOCAL_CACHE_DIR / "matplotlib"))

import torch

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
IMAGE_ROOT = Path(
    os.environ.get("VENOSCAN_IMAGE_ROOT", str(RAW_DIR / "SnakeCLEF2023-medium_size"))
)
PROCESSED_DIR = DATA_DIR / "processed"
CHECKPOINTS_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"
RELEASE_DIR = ROOT / "release"

TRAIN_CSV = PROCESSED_DIR / "train.csv"
VAL_CSV = PROCESSED_DIR / "val.csv"
TEST_CSV = PROCESSED_DIR / "test.csv"
BOXES_CSV = PROCESSED_DIR / "crop_boxes.csv"

SPECIES_MAP_JSON = (
    PROCESSED_DIR / "species_map.json"
    if (PROCESSED_DIR / "species_map.json").exists()
    else RELEASE_DIR / "species_map.json"
)
COUNTRY_PRIORS_NPZ = RELEASE_DIR / "country_priors.npz"

SEED = 42

# Automatic cross-platform hardware detection (NVIDIA CUDA -> Apple MPS -> CPU)
if torch.cuda.is_available():
    DEVICE = "cuda"
    USE_BF16 = bool(torch.cuda.is_bf16_supported())
    PIN_MEMORY = True
    NUM_WORKERS = 4
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    DEVICE = "mps"
    USE_BF16 = False
    PIN_MEMORY = False
    NUM_WORKERS = 0
else:
    DEVICE = "cpu"
    USE_BF16 = False
    PIN_MEMORY = False
    NUM_WORKERS = 0

PERSISTENT_WORKERS = NUM_WORKERS > 0

if (RELEASE_DIR / "yolov8m-oiv7.pt").exists():
    YOLO_WEIGHTS = RELEASE_DIR / "yolov8m-oiv7.pt"
else:
    YOLO_WEIGHTS = CHECKPOINTS_DIR / "yolov8m-oiv7.pt"

YOLO_SAVE_CONF = 0.10
YOLO_USE_CONF = 0.20
CROP_MARGIN_TRAIN = (0.05, 0.25)
CROP_MARGIN_EVAL = 0.15

TINY_BACKBONE = "convnextv2_tiny.fcmae_ft_in22k_in1k_384"
BASE_BACKBONE = "convnextv2_base.fcmae_ft_in22k_in1k_384"
ENSEMBLE_BACKBONE = "tf_efficientnetv2_m.in21k_ft_in1k"

IMG_SIZE_STAGE1 = 224
IMG_SIZE_STAGE3 = 384
EMA_DECAY = 0.9995
DROP_PATH_RATE = 0.2
LLRD = 0.85
SAMPLER_MAX_WEIGHT_RATIO = 20.0

FN_COST = 5.0
FP_COST = 2.0
FOCAL_POS_WEIGHT = 2.5
FOCAL_GAMMA = 2.0
LABEL_SMOOTHING = 0.10
LAMBDA_SPECIES = 0.6
LAMBDA_CONSISTENCY = 0.2
EARLY_STOP_PATIENCE = 5
