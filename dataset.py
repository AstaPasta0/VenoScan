import random
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image, ImageOps
from torch.utils.data import Dataset, WeightedRandomSampler

import config


def worker_init_fn(worker_id: int) -> None:
    cv2.setNumThreads(0)
    cv2.ocl.setUseOpenCL(False)
    seed = config.SEED + worker_id
    random.seed(seed)
    np.random.seed(seed)


def load_box_lookup(
    boxes_csv: Path,
) -> dict[str, tuple[float, float, float, float, float]]:
    df = pd.read_csv(boxes_csv, usecols=["image_path", "x1", "y1", "x2", "y2", "conf"])
    return {
        row.image_path: (
            float(row.x1),
            float(row.y1),
            float(row.x2),
            float(row.y2),
            float(row.conf),
        )
        for row in df.itertuples(index=False)
    }


def build_transforms(
    img_size: int,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    is_train: bool,
    light_aug: bool = False,
) -> A.Compose:
    if not is_train:
        return A.Compose(
            [
                A.Resize(img_size, img_size),
                A.Normalize(mean=mean, std=std),
                ToTensorV2(),
            ]
        )

    if light_aug:
        return A.Compose(
            [
                A.RandomResizedCrop(
                    size=(img_size, img_size),
                    scale=(0.85, 1.0),
                    ratio=(0.9, 1.1),
                    p=1.0,
                ),
                A.HorizontalFlip(p=0.5),
                A.Rotate(limit=15, border_mode=cv2.BORDER_REFLECT_101, p=0.4),
                A.RandomBrightnessContrast(
                    brightness_limit=0.10, contrast_limit=0.10, p=0.4
                ),
                A.Normalize(mean=mean, std=std),
                ToTensorV2(),
            ]
        )

    # Hue shifts and cross-class MixUp are intentionally omitted to preserve warning coloration.
    return A.Compose(
        [
            A.RandomResizedCrop(
                size=(img_size, img_size), scale=(0.75, 1.0), ratio=(0.85, 1.15), p=1.0
            ),
            A.HorizontalFlip(p=0.5),
            A.Rotate(limit=25, border_mode=cv2.BORDER_REFLECT_101, p=0.5),
            A.RandomBrightnessContrast(
                brightness_limit=0.15, contrast_limit=0.15, p=0.5
            ),
            A.MotionBlur(blur_limit=(3, 5), p=0.15),
            A.CoarseDropout(
                num_holes_range=(1, 6),
                hole_height_range=(0.05, 0.15),
                hole_width_range=(0.05, 0.15),
                p=0.3,
            ),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ]
    )


def build_species_sampler(df: pd.DataFrame) -> WeightedRandomSampler:
    counts = df["species_idx"].value_counts().to_dict()
    weights = np.array(
        [1.0 / np.sqrt(counts[s]) for s in df["species_idx"]], dtype=np.float64
    )
    min_w = weights.min()
    weights = np.minimum(weights, min_w * config.SAMPLER_MAX_WEIGHT_RATIO)
    return WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(df),
        replacement=True,
    )


class SnakeDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        img_root: Path,
        transform: A.Compose,
        use_crops: bool = False,
        box_lookup: dict | None = None,
        is_train: bool = False,
    ):
        self.img_root = img_root
        self.transform = transform
        self.use_crops = use_crops
        self.box_lookup = box_lookup if use_crops else None
        self.is_train = is_train

        self.image_paths = df["image_path"].tolist()
        self.venomous = df["venomous"].to_numpy(dtype=np.float32)
        self.species_idx = df["species_idx"].to_numpy(dtype=np.int64)

    def __len__(self) -> int:
        return len(self.image_paths)

    def _crop_with_margin(self, img_np: np.ndarray, rel_path: str) -> np.ndarray:
        if self.box_lookup is None:
            return img_np
        box = self.box_lookup.get(rel_path)
        if box is None:
            return img_np

        x1, y1, x2, y2, conf = box
        if conf < config.YOLO_USE_CONF:
            return img_np

        h, w = img_np.shape[:2]
        bw, bh = x2 - x1, y2 - y1
        if bw < 16.0 or bh < 16.0:
            return img_np

        margin = (
            random.uniform(*config.CROP_MARGIN_TRAIN)
            if self.is_train
            else config.CROP_MARGIN_EVAL
        )
        ix1 = max(0, int(round(x1 - margin * bw)))
        iy1 = max(0, int(round(y1 - margin * bh)))
        ix2 = min(w, int(round(x2 + margin * bw)))
        iy2 = min(h, int(round(y2 + margin * bh)))

        if (ix2 - ix1) < 16 or (iy2 - iy1) < 16:
            return img_np
        return img_np[iy1:iy2, ix1:ix2]

    def __getitem__(self, idx: int):
        rel_path = self.image_paths[idx]
        with Image.open(self.img_root / rel_path) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            img_np = np.asarray(img)

        if self.use_crops:
            img_np = self._crop_with_margin(img_np, rel_path)

        tensor = self.transform(image=img_np)["image"]
        return (
            tensor,
            torch.tensor(self.venomous[idx], dtype=torch.float32),
            torch.tensor(self.species_idx[idx], dtype=torch.long),
        )
