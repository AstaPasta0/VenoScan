import config  # Initializes zero-trace local .cache paths before other imports

import argparse
import contextlib
import io
import json
import random
import textwrap
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image, ImageOps
from pytorch_grad_cam import LayerCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from ultralytics import YOLO

from dataset import build_transforms
from model import BinaryHeadWrapper, create_model
from species_kb import country_name, lookup_species_info

NON_SNAKE_KEYWORDS = (
    "car",
    "vehicle",
    "truck",
    "bus",
    "motorcycle",
    "bicycle",
    "airplane",
    "boat",
    "train",
    "cat",
    "dog",
    "horse",
    "cow",
    "sheep",
    "pig",
    "bear",
    "elephant",
    "giraffe",
    "zebra",
    "bird",
    "duck",
    "chicken",
    "owl",
    "eagle",
    "fish",
    "shark",
    "whale",
    "chair",
    "table",
    "couch",
    "bed",
    "desk",
    "sofa",
    "toilet",
    "sink",
    "laptop",
    "computer",
    "keyboard",
    "mouse",
    "monitor",
    "television",
    "phone",
    "camera",
    "watch",
    "clock",
    "building",
    "house",
    "skyscraper",
    "bridge",
    "window",
    "door",
    "book",
    "bottle",
    "cup",
    "mug",
    "pizza",
    "burger",
    "cake",
    "bread",
    "sandwich",
    "banana",
    "apple",
    "orange",
    "coffee",
    "shoe",
    "boot",
    "hat",
    "shirt",
    "jacket",
    "dress",
    "pants",
    "sunglasses",
    "backpack",
    "umbrella",
    "human face",
    "man",
    "woman",
    "boy",
    "girl",
    "person",
)

REPTILE_SAFE_KEYWORDS = (
    "snake",
    "reptile",
    "lizard",
    "worm",
    "caterpillar",
    "crocodile",
    "alligator",
    "tortoise",
    "turtle",
    "animal",
)


class SignedLogitTarget:
    """Backpropagates +bin_logit for Venomous evidence or -bin_logit for Harmless evidence."""

    def __init__(self, sign: float = 1.0):
        self.sign = float(sign)

    def __call__(self, model_output: torch.Tensor) -> torch.Tensor:
        return self.sign * model_output.sum()


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def safe_logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def apply_dual_head_calibrator(
    bin_logit: np.ndarray, p_agg: np.ndarray, cal: dict
) -> np.ndarray:
    return sigmoid_np(
        cal["w_bin"] * bin_logit + cal["w_agg"] * safe_logit(p_agg) + cal["b"]
    )


def draw_dashed_rect(
    img: np.ndarray,
    rect: tuple[int, int, int, int],
    color: tuple[int, int, int],
    thickness: int,
    dash: int = 12,
    gap: int = 8,
    outline: bool = True,
) -> None:
    x1, y1, x2, y2 = rect
    step = dash + gap
    for x in range(x1, x2, step):
        xe = min(x + dash, x2)
        if outline:
            cv2.line(img, (x, y1), (xe, y1), (20, 20, 20), thickness + 2)
            cv2.line(img, (x, y2), (xe, y2), (20, 20, 20), thickness + 2)
        cv2.line(img, (x, y1), (xe, y1), color, thickness)
        cv2.line(img, (x, y2), (xe, y2), color, thickness)
    for y in range(y1, y2, step):
        ye = min(y + dash, y2)
        if outline:
            cv2.line(img, (x1, y), (x1, ye), (20, 20, 20), thickness + 2)
            cv2.line(img, (x2, y), (x2, ye), (20, 20, 20), thickness + 2)
        cv2.line(img, (x1, y), (x1, ye), color, thickness)
        cv2.line(img, (x2, y), (x2, ye), color, thickness)


def draw_localization_visual(
    orig_rgb: np.ndarray,
    raw_box: tuple[int, int, int, int] | None,
    crop_rect: tuple[int, int, int, int] | None,
    status: str,
) -> np.ndarray:
    """Visualize YOLO crop region with unambiguous, high-contrast per-state styling."""
    h, w = orig_rgb.shape[:2]
    thick = max(2, min(h, w) // 130)

    if status == "detected" and crop_rect is not None:
        ix1, iy1, ix2, iy2 = crop_rect
        vis = (orig_rgb.astype(np.float32) * 0.34).astype(np.uint8)
        vis[iy1:iy2, ix1:ix2] = orig_rgb[iy1:iy2, ix1:ix2]
        if raw_box is not None:
            rx1 = max(thick + 1, raw_box[0])
            ry1 = max(thick + 1, raw_box[1])
            rx2 = min(w - 2 - thick, raw_box[2])
            ry2 = min(h - 2 - thick, raw_box[3])
            draw_dashed_rect(
                vis,
                (rx1, ry1, rx2, ry2),
                color=(251, 191, 36),
                thickness=max(2, thick),
                dash=max(10, thick * 4),
                gap=max(6, thick * 3),
                outline=True,
            )
        bx1, by1 = max(thick, ix1), max(thick, iy1)
        bx2, by2 = min(w - 1 - thick, ix2), min(h - 1 - thick, iy2)
        cv2.rectangle(vis, (bx1, by1), (bx2, by2), (16, 185, 129), thick + 1)
        return vis

    if status == "non_snake_warning" and crop_rect is not None:
        ix1, iy1, ix2, iy2 = crop_rect
        vis = (orig_rgb.astype(np.float32) * 0.38).astype(np.uint8)
        vis[iy1:iy2, ix1:ix2] = orig_rgb[iy1:iy2, ix1:ix2]
        cv2.rectangle(vis, (ix1, iy1), (ix2, iy2), (220, 38, 38), thick + 1)
        return vis

    vis = orig_rgb.copy()
    pad = max(4, thick + 1)
    if status == "manual_full_frame":
        cv2.rectangle(
            vis, (pad, pad), (w - 1 - pad, h - 1 - pad), (59, 130, 246), thick + 1
        )
    else:
        draw_dashed_rect(
            vis,
            (pad, pad, w - 1 - pad, h - 1 - pad),
            color=(148, 163, 184),
            thickness=max(2, thick),
            dash=max(12, thick * 5),
            gap=max(8, thick * 3),
            outline=True,
        )
    return vis


def get_amp_context():
    if config.DEVICE == "cuda":
        dtype = torch.bfloat16 if config.USE_BF16 else torch.float16
        return torch.amp.autocast("cuda", dtype=dtype)
    return contextlib.nullcontext()


def forward_with_tta(model: torch.nn.Module, x: torch.Tensor, use_tta: bool):
    with get_amp_context():
        out0 = model(x)
        if not use_tta:
            sp0 = (
                out0["species_logit"].float()
                if out0["species_logit"] is not None
                else None
            )
            return out0["bin_logit"].float(), sp0

        out1 = model(torch.flip(x, dims=[-1]))
        h, w = x.shape[-2], x.shape[-1]
        dh, dw = max(1, int(round(h * 0.05))), max(1, int(round(w * 0.05)))
        x_zoom = F.interpolate(
            x[:, :, dh : h - dh, dw : w - dw],
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )
        out2 = model(x_zoom)
        out3 = model(torch.flip(x_zoom, dims=[-1]))

    bin_logit = 0.25 * (
        out0["bin_logit"].float()
        + out1["bin_logit"].float()
        + out2["bin_logit"].float()
        + out3["bin_logit"].float()
    )
    sp_logit = None
    if out0["species_logit"] is not None:
        sp_logit = 0.25 * (
            out0["species_logit"].float()
            + out1["species_logit"].float()
            + out2["species_logit"].float()
            + out3["species_logit"].float()
        )
    return bin_logit, sp_logit


def get_device_label() -> str:
    if config.DEVICE == "cuda":
        return f"GPU: {torch.cuda.get_device_name(0)}"
    if config.DEVICE == "mps":
        return "Apple Silicon (MPS)"
    return "CPU Mode (Fast 1-View)"


def _resolve_existing(candidates: list[Path], desc: str) -> Path:
    for p in candidates:
        if p.exists():
            return p
    tried = "\n  - ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"Could not locate {desc}. Checked:\n  - {tried}\n"
        "Tip: Run 'python download_weights.py' to download the VenoScan release weights."
    )


def _fit_preview(img_np: np.ndarray, max_side: int = 900) -> np.ndarray:
    h, w = img_np.shape[:2]
    if max(h, w) <= max_side:
        return img_np
    scale = max_side / max(h, w)
    return cv2.resize(
        img_np,
        (int(round(w * scale)), int(round(h * scale))),
        interpolation=cv2.INTER_AREA,
    )


def _letterbox_square(img: np.ndarray, size: int = 384, bg: int = 20) -> np.ndarray:
    h, w = img.shape[:2]
    scale = size / max(1, max(h, w))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(
        img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    )
    canvas = np.full((size, size, 3), bg, dtype=np.uint8)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


class VenoScanEngine:
    """Standalone, cross-platform VenoScan inference engine (CUDA / Apple MPS / CPU)."""

    def __init__(self):
        self._lock = threading.Lock()
        cv2.setNumThreads(0)
        self.device = config.DEVICE
        self.device_label = get_device_label()
        self.default_tta = self.device != "cpu"

        species_path = _resolve_existing(
            [
                config.RELEASE_DIR / "species_map.json",
                config.PROCESSED_DIR / "species_map.json",
            ],
            "species_map.json",
        )
        with open(species_path, "r", encoding="utf-8") as f:
            species_map = json.load(f)
        self.num_species = int(species_map["num_species"])
        self.ven_mask_np = np.array(species_map["venomous_mask"], dtype=np.float32)
        self.idx_to_binomial = {
            int(k): v for k, v in species_map["idx_to_binomial"].items()
        }

        cal_path = _resolve_existing(
            [
                config.RELEASE_DIR / "calibration_params.json",
                config.RESULTS_DIR / "calibration_params.json",
            ],
            "calibration_params.json",
        )
        with open(cal_path, "r", encoding="utf-8") as f:
            cal_params = json.load(f)
        self.ens = cal_params["ensemble"]
        self.w6 = float(self.ens["weight_convnext_base"])
        self.w7 = float(self.ens["weight_effnetv2_m"])

        self.country_codes, self.country_prior_mat, self.country_priors = (
            self._load_country_priors()
        )
        self.supported_countries = sorted(
            self.country_priors.keys(), key=lambda c: country_name(c).lower()
        )

        print(f"Loading VenoScan on [{self.device_label}]...", flush=True)
        yolo_path = (
            config.RELEASE_DIR / "yolov8m-oiv7.pt"
            if (config.RELEASE_DIR / "yolov8m-oiv7.pt").exists()
            else (
                config.CHECKPOINTS_DIR / "yolov8m-oiv7.pt"
                if (config.CHECKPOINTS_DIR / "yolov8m-oiv7.pt").exists()
                else Path("yolov8m-oiv7.pt")
            )
        )
        self.yolo = YOLO(str(yolo_path))
        self.yolo_device = 0 if self.device == "cuda" else self.device
        names_lower = {int(k): str(v).lower() for k, v in self.yolo.names.items()}
        self.snake_ids = {k for k, v in names_lower.items() if "snake" in v}
        self.reptile_ids = {k for k, v in names_lower.items() if "reptile" in v}
        self.reptile_safe_ids = {
            k
            for k, v in names_lower.items()
            if any(w in v for w in REPTILE_SAFE_KEYWORDS)
        }
        self.non_snake_ids = {
            k
            for k, v in names_lower.items()
            if k not in self.reptile_safe_ids
            and any(w in v for w in NON_SNAKE_KEYWORDS)
        }

        ckpt6 = _resolve_existing(
            [
                config.RELEASE_DIR / "venoscan_convnextv2_base_384_fp16.pt",
                config.CHECKPOINTS_DIR / "exp6_convnextv2_base_384" / "best.pt",
            ],
            "ConvNeXt-V2-Base 384 weights",
        )
        ckpt7 = _resolve_existing(
            [
                config.RELEASE_DIR / "venoscan_effnetv2_m_384_fp16.pt",
                config.CHECKPOINTS_DIR / "exp7_effnetv2_m_384" / "best.pt",
            ],
            "EfficientNetV2-M 384 weights",
        )
        self.m6, self.tf6, self.sz6 = self._load_member(ckpt6)
        self.m7, self.tf7, self.sz7 = self._load_member(ckpt7)
        self.cam_wrap6 = BinaryHeadWrapper(self.m6).to(self.device).float().eval()
        self.cam_wrap7 = BinaryHeadWrapper(self.m7).to(self.device).float().eval()
        self.cam_layer6 = self.m6.backbone.stages[-2].blocks[
            -1
        ]  # 24x24 Stage-3 (sink-free)
        self.cam_layer7 = (
            self.m7.backbone.bn2
            if hasattr(self.m7.backbone, "bn2")
            else self.m7.backbone.conv_head
        )
        print(
            f"VenoScan ready ({self.device_label} | {len(self.supported_countries)} countries loaded).",
            flush=True,
        )

    def _load_country_priors(
        self,
    ) -> tuple[list[str], np.ndarray | None, dict[str, np.ndarray]]:
        if config.COUNTRY_PRIORS_NPZ.exists():
            data = np.load(config.COUNTRY_PRIORS_NPZ, allow_pickle=False)
            raw_codes = [str(c).strip().upper() for c in data["codes"]]
            raw_mat = data["log_priors"].astype(np.float32)
            keep = [i for i, c in enumerate(raw_codes) if c not in ("UNKNOWN", "", "NAN", "NONE")]
            codes = [raw_codes[i] for i in keep]
            mat = raw_mat[keep]
            return codes, mat, {c: mat[i] for i, c in enumerate(codes)}

        if config.TRAIN_CSV.exists():
            from evaluate import build_country_log_priors

            train_df = pd.read_csv(config.TRAIN_CSV)
            d = build_country_log_priors(
                train_df,
                self.num_species,
                smoothing=float(self.ens["country_prior"]["smoothing"]),
            )
            codes = sorted(d.keys())
            mat = np.stack([d[c] for c in codes], axis=0).astype(np.float32)
            return codes, mat, d
        return [], None, {}

    def _species_top_countries(self, sp_idx: int) -> list[str]:
        if self.country_prior_mat is None or len(self.country_codes) == 0:
            return []
        probs = np.exp(self.country_prior_mat[:, sp_idx])
        order = np.argsort(-probs)
        return [self.country_codes[int(i)] for i in order[:5] if probs[int(i)] >= 0.06]

    def _load_member(self, ckpt_path: Path):
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        exp_cfg = ckpt["exp_cfg"]
        mean, std = tuple(ckpt["mean"]), tuple(ckpt["std"])
        model, _, _ = create_model(
            arch=exp_cfg["arch"],
            num_species=self.num_species,
            dual_head=exp_cfg["dual_head"],
            pretrained=False,
            grad_checkpointing=False,
        )
        raw_state = ckpt.get("ema_state") or ckpt["model_state"]
        state_f32 = {
            k: (v.float() if torch.is_floating_point(v) else v)
            for k, v in raw_state.items()
        }
        model.load_state_dict(state_f32)
        model = model.to(self.device).float().eval()
        tf = build_transforms(exp_cfg["img_size"], mean, std, is_train=False)
        return model, tf, int(exp_cfg["img_size"])

    def detect_and_crop(self, img_np: np.ndarray) -> dict:
        h, w = img_np.shape[:2]
        pil_rgb = Image.fromarray(img_np)
        res = self.yolo.predict(
            pil_rgb,
            imgsz=512,
            conf=0.08,
            iou=0.5,
            verbose=False,
            device=self.yolo_device,
        )[0]

        snake_cands, reptile_cands, safe_wildlife, non_snake_cands = [], [], [], []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            for box, conf, cl in zip(xyxy, confs, clss):
                lbl = str(self.yolo.names[cl])
                item = (float(conf), box, lbl)
                if cl in self.snake_ids:
                    snake_cands.append(item)
                elif cl in self.reptile_ids:
                    reptile_cands.append(item)
                elif cl in self.reptile_safe_ids:
                    safe_wildlife.append(item)
                elif cl in self.non_snake_ids:
                    non_snake_cands.append(item)

        snake_cands.sort(key=lambda t: t[0], reverse=True)
        reptile_cands.sort(key=lambda t: t[0], reverse=True)
        safe_wildlife.sort(key=lambda t: t[0], reverse=True)
        non_snake_cands.sort(key=lambda t: t[0], reverse=True)

        chosen = None
        if snake_cands and snake_cands[0][0] >= config.YOLO_USE_CONF:
            chosen = snake_cands[0]
        elif reptile_cands and reptile_cands[0][0] >= config.YOLO_USE_CONF:
            chosen = reptile_cands[0]

        if chosen is not None:
            conf, box, lbl = chosen
            x1, y1, x2, y2 = box
            rx1, ry1 = max(0, int(round(x1))), max(0, int(round(y1)))
            rx2, ry2 = min(w, int(round(x2))), min(h, int(round(y2)))
            bw, bh = x2 - x1, y2 - y1
            m = config.CROP_MARGIN_EVAL
            ix1 = max(0, int(round(x1 - m * bw)))
            iy1 = max(0, int(round(y1 - m * bh)))
            ix2 = min(w, int(round(x2 + m * bw)))
            iy2 = min(h, int(round(y2 + m * bh)))
            if (ix2 - ix1) >= 16 and (iy2 - iy1) >= 16:
                crop_area = float((ix2 - ix1) * (iy2 - iy1))
                bg_cut = max(0.0, (1.0 - crop_area / max(1.0, float(h * w))) * 100.0)
                if bg_cut >= 2.0:
                    lbl_txt = (
                        f"YOLO {lbl} ({conf * 100:.0f}%) · {bg_cut:.0f}% bg removed"
                    )
                else:
                    lbl_txt = (
                        f"YOLO {lbl} ({conf * 100:.0f}%) · Snake fills frame (0% cut)"
                    )
                return {
                    "status": "detected",
                    "crop_rgb": img_np[iy1:iy2, ix1:ix2],
                    "raw_box": (rx1, ry1, rx2, ry2),
                    "rect": (ix1, iy1, ix2, iy2),
                    "conf": conf,
                    "bg_cut_pct": round(bg_cut, 1),
                    "orig_dims": f"{w}×{h}",
                    "crop_dims": f"{ix2 - ix1}×{iy2 - iy1}",
                    "label": lbl_txt,
                    "non_snake_object": None,
                }

        has_wildlife_hint = bool(snake_cands or reptile_cands or safe_wildlife)
        if not has_wildlife_hint and non_snake_cands and non_snake_cands[0][0] >= 0.65:
            o_conf, o_box, o_lbl = non_snake_cands[0]
            orect = (
                max(0, int(round(o_box[0]))),
                max(0, int(round(o_box[1]))),
                min(w, int(round(o_box[2]))),
                min(h, int(round(o_box[3]))),
            )
            return {
                "status": "non_snake_warning",
                "crop_rgb": img_np,
                "raw_box": orect,
                "rect": orect,
                "conf": o_conf,
                "bg_cut_pct": 0.0,
                "orig_dims": f"{w}×{h}",
                "crop_dims": f"{w}×{h}",
                "label": f"Non-snake detected: {o_lbl} ({o_conf * 100:.0f}%)",
                "non_snake_object": f"{o_lbl} ({o_conf * 100:.0f}%)",
            }

        return {
            "status": "fallback",
            "crop_rgb": img_np,
            "raw_box": None,
            "rect": None,
            "conf": 0.0,
            "bg_cut_pct": 0.0,
            "orig_dims": f"{w}×{h}",
            "crop_dims": f"{w}×{h}",
            "label": "Auto full-frame fallback (no YOLO box ≥ 20%)",
            "non_snake_object": None,
        }

    def _compute_ensemble_cam(
        self, crop_rgb: np.ndarray, target_sign: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute sink-free LayerCAM (dual-backbone 65/35 on GPU/MPS; fast Stage-3 ConvNeXt on CPU)."""
        target = [SignedLogitTarget(sign=target_sign)]
        x6 = self.tf6(image=crop_rgb)["image"].unsqueeze(0).to(self.device).float()

        cam6 = LayerCAM(model=self.cam_wrap6, target_layers=[self.cam_layer6])
        try:
            with torch.enable_grad():
                g6 = np.nan_to_num(
                    cam6(input_tensor=x6, targets=target)[0],
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )
        finally:
            cam6.activations_and_grads.release()
            self.m6.zero_grad(set_to_none=True)

        if self.device == "cpu":
            blended = g6.astype(np.float32)
        else:
            x7 = self.tf7(image=crop_rgb)["image"].unsqueeze(0).to(self.device).float()
            cam7 = LayerCAM(model=self.cam_wrap7, target_layers=[self.cam_layer7])
            try:
                with torch.enable_grad():
                    g7 = np.nan_to_num(
                        cam7(input_tensor=x7, targets=target)[0],
                        nan=0.0,
                        posinf=0.0,
                        neginf=0.0,
                    )
            finally:
                cam7.activations_and_grads.release()
                self.m7.zero_grad(set_to_none=True)

            if g7.shape != g6.shape:
                g7 = cv2.resize(
                    g7, (g6.shape[1], g6.shape[0]), interpolation=cv2.INTER_LINEAR
                )
            blended = (0.65 * g6 + 0.35 * g7).astype(np.float32)

        b_min, b_max = float(blended.min()), float(blended.max())
        if b_max - b_min > 1e-6:
            blended = (blended - b_min) / (b_max - b_min)
        else:
            blended = np.zeros_like(blended, dtype=np.float32)

        crop_384 = cv2.resize(
            crop_rgb, (self.sz6, self.sz6), interpolation=cv2.INTER_AREA
        )
        heatmap_rgb = show_cam_on_image(
            crop_384.astype(np.float32) / 255.0,
            blended,
            use_rgb=True,
            image_weight=0.52,
        )
        return crop_384, heatmap_rgb

    def predict_images(
        self,
        rgb_images: list[np.ndarray],
        country_code: str | None = None,
        force_full_frame: bool = False,
        bypass_gate: bool = False,
        force_analyze: bool = False,
        use_tta: bool | None = None,
    ) -> dict:
        if not rgb_images:
            raise ValueError("At least one RGB image is required.")
        for im in rgb_images:
            if im.ndim != 3 or min(im.shape[0], im.shape[1]) < 16:
                raise ValueError(
                    "Each image must be a valid RGB photo at least 16×16 pixels."
                )

        t0 = time.perf_counter()
        run_tta = self.default_tta if use_tta is None else bool(use_tta)
        skip_yolo = bool(force_full_frame or force_analyze)

        with self._lock:
            raw_code = country_code.strip().upper() if country_code else None
            code = None if raw_code in (None, "", "UNKNOWN", "NAN", "NONE") else raw_code
            use_geo = bool(code and code in self.country_priors)
            prior_vec = (
                self.country_priors[code]
                if use_geo
                else np.zeros(self.num_species, dtype=np.float32)
            )

            if skip_yolo:
                detections = []
                for img in rgb_images:
                    h, w = img.shape[:2]
                    detections.append(
                        {
                            "status": "manual_full_frame",
                            "crop_rgb": img,
                            "raw_box": None,
                            "rect": None,
                            "conf": 0.0,
                            "bg_cut_pct": 0.0,
                            "orig_dims": f"{w}×{h}",
                            "crop_dims": f"{w}×{h}",
                            "label": "Manual Override: Full frame retained (YOLO skipped)",
                            "non_snake_object": None,
                        }
                    )
                all_non_snake = False
            else:
                detections = [self.detect_and_crop(img) for img in rgb_images]
                all_non_snake = all(
                    d["status"] == "non_snake_warning" for d in detections
                )

            if all_non_snake and not bypass_gate:
                per_photo = []
                for idx, (orig, det) in enumerate(zip(rgb_images, detections), start=1):
                    loc_vis = draw_localization_visual(
                        orig, det["raw_box"], det["rect"], det["status"]
                    )
                    crop_384 = cv2.resize(
                        orig, (self.sz6, self.sz6), interpolation=cv2.INTER_AREA
                    )
                    per_photo.append(
                        {
                            "index": idx,
                            "orig_rgb": _fit_preview(orig),
                            "localized_rgb": _fit_preview(loc_vis),
                            "crop_rgb": crop_384,
                            "heatmap_rgb": None,
                            "localization": det["label"],
                            "status": det["status"],
                            "bg_cut_pct": 0.0,
                            "orig_dims": det["orig_dims"],
                            "crop_dims": det["crop_dims"],
                            "risk_pct": None,
                        }
                    )
                first_det = detections[0]
                return {
                    "rejected_non_snake": True,
                    "warning": (
                        f"No snake was detected in the uploaded image(s). The detector identified "
                        f"{first_det['non_snake_object']} instead. If a camouflaged snake is present, "
                        f"click 'Run Full-Frame Anyway' below."
                    ),
                    "localization": first_det["label"],
                    "orig_rgb": per_photo[0]["orig_rgb"],
                    "boxed_rgb": per_photo[0]["localized_rgb"],
                    "crop_rgb": per_photo[0]["crop_rgb"],
                    "heatmap_rgb": None,
                    "per_photo": per_photo,
                    "verdict": "NO SNAKE DETECTED",
                    "risk_pct": None,
                    "tau_pct": None,
                    "mode_label": "Non-Snake Safety Check",
                    "n_images": len(rgb_images),
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                    "telemetry": None,
                    "top5": [],
                    "primary_species": None,
                }

            per_img_probs, per_img_sp_logits = [], []
            b6_probs, b7_probs, agg_probs = [], [], []
            cal_block = (
                self.ens["country_prior"] if use_geo else self.ens["visual_only"]
            )

            for det in detections:
                crop = det["crop_rgb"]
                with torch.no_grad():
                    x6 = self.tf6(image=crop)["image"].unsqueeze(0).to(self.device)
                    x7 = self.tf7(image=crop)["image"].unsqueeze(0).to(self.device)

                    b6, s6 = forward_with_tta(self.m6, x6, use_tta=run_tta)
                    b7, s7 = forward_with_tta(self.m7, x7, use_tta=run_tta)

                    b6_val = float(b6.item())
                    b7_val = float(b7.item())
                    b6_probs.append(float(sigmoid_np(np.array([b6_val]))[0]))
                    b7_probs.append(float(sigmoid_np(np.array([b7_val]))[0]))

                    b_ens = self.w6 * b6_val + self.w7 * b7_val
                    s_ens = (
                        (self.w6 * s6 + self.w7 * s7)
                        .squeeze(0)
                        .cpu()
                        .numpy()
                        .astype(np.float32)
                    )
                    s_adj = (
                        s_ens + float(self.ens["country_prior"]["beta"]) * prior_vec
                        if use_geo
                        else s_ens
                    )

                    s_exp = np.exp(s_adj - s_adj.max())
                    p_sp = s_exp / s_exp.sum()
                    p_agg = float((p_sp * self.ven_mask_np).sum())
                    agg_probs.append(p_agg)

                    p_cal = float(
                        apply_dual_head_calibrator(
                            np.array([b_ens]),
                            np.array([p_agg]),
                            cal_block["calibrator"],
                        )[0]
                    )
                    per_img_probs.append(p_cal)
                    per_img_sp_logits.append(s_adj)

            final_prob = float(np.mean(per_img_probs))
            tau = float(
                cal_block["tau_obs"] if len(rgb_images) > 1 else cal_block["tau_image"]
            )
            verdict = "VENOMOUS" if final_prob >= tau else "HARMLESS"
            cam_sign = 1.0 if verdict == "VENOMOUS" else -1.0

            per_photo = []
            for idx, (orig, det, p_cal) in enumerate(
                zip(rgb_images, detections, per_img_probs), start=1
            ):
                crop_384, heatmap_rgb = self._compute_ensemble_cam(
                    det["crop_rgb"], target_sign=cam_sign
                )
                loc_vis = draw_localization_visual(
                    orig, det["raw_box"], det["rect"], det["status"]
                )
                per_photo.append(
                    {
                        "index": idx,
                        "orig_rgb": _fit_preview(orig),
                        "localized_rgb": _fit_preview(loc_vis),
                        "crop_rgb": crop_384,
                        "heatmap_rgb": heatmap_rgb,
                        "localization": det["label"],
                        "status": det["status"],
                        "bg_cut_pct": det["bg_cut_pct"],
                        "orig_dims": det["orig_dims"],
                        "crop_dims": det["crop_dims"],
                        "risk_pct": round(p_cal * 100.0, 1),
                    }
                )

            mean_sp_logits = np.mean(per_img_sp_logits, axis=0)
            sp_exp = np.exp(mean_sp_logits - mean_sp_logits.max())
            sp_probs = sp_exp / sp_exp.sum()

            top5_idx = np.argsort(-sp_probs)[:5]
            top5 = []
            for rank, idx_val in enumerate(top5_idx, start=1):
                sp_i = int(idx_val)
                binom = self.idx_to_binomial[sp_i]
                is_ven = bool(self.ven_mask_np[sp_i] > 0.5)
                info = lookup_species_info(
                    binom, is_ven, self._species_top_countries(sp_i)
                )
                top5.append(
                    {
                        "rank": rank,
                        "species": binom,
                        "common_name": info["common_name"],
                        "family": info["family"],
                        "venom_profile": info["venom_profile"],
                        "note": info["note"],
                        "regions": info["regions"],
                        "wiki_url": info["wiki_url"],
                        "reptile_db_url": info["reptile_db_url"],
                        "prob_pct": round(float(sp_probs[sp_i]) * 100.0, 2),
                        "venomous": is_ven,
                    }
                )

            tta_tag = "4-View TTA" if run_tta else "Fast 1-View"
            mode_label = (
                f"VenoScan-Geo — {country_name(code)} ({code}), {tta_tag}"
                if use_geo
                else f"VenoScan Visual-Only, {tta_tag}"
            )
            warning_msg = None
            if skip_yolo:
                warning_msg = "Full-frame override active: YOLOv8m-oiv7 cropping and the non-snake check were bypassed."
            elif code and not use_geo:
                warning_msg = (
                    f"Country '{code}' had no prior records; used Visual-Only VenoScan."
                )

            cnx_mean = float(np.mean(b6_probs)) * 100.0
            eff_mean = float(np.mean(b7_probs)) * 100.0
            diff = abs(cnx_mean - eff_mean)
            agreement = (
                "Strong Agreement"
                if diff < 18.0
                else (
                    "Moderate Agreement" if diff < 35.0 else "Divergent — Inspect Crop"
                )
            )

            return {
                "rejected_non_snake": False,
                "warning": warning_msg,
                "localization": per_photo[0]["localization"],
                "orig_rgb": per_photo[0]["orig_rgb"],
                "boxed_rgb": per_photo[0]["localized_rgb"],
                "crop_rgb": per_photo[0]["crop_rgb"],
                "heatmap_rgb": per_photo[0]["heatmap_rgb"],
                "per_photo": per_photo,
                "verdict": verdict,
                "risk_pct": round(final_prob * 100.0, 2),
                "tau_pct": round(tau * 100.0, 1),
                "mode_label": mode_label,
                "n_images": len(rgb_images),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "telemetry": {
                    "convnext_raw_pct": round(cnx_mean, 1),
                    "effnet_raw_pct": round(eff_mean, 1),
                    "species_agg_pct": round(float(np.mean(agg_probs)) * 100.0, 1),
                    "agreement": agreement,
                    "weights": f"{int(round(self.w6 * 100))}% ConvNeXt-V2-Base + {int(round(self.w7 * 100))}% EfficientNetV2-M",
                    "device": self.device_label,
                },
                "top5": top5,
                "primary_species": top5[0] if top5 else None,
            }


def render_triage_card_bytes(result: dict, photo_idx: int = 0) -> bytes:
    """Thread-safe, zero-overlap 2-row clinical PNG report card renderer."""
    buf = io.BytesIO()
    if result["rejected_non_snake"]:
        fig = Figure(figsize=(7.2, 5.4), facecolor="white")
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(111)
        ax.imshow(result["boxed_rgb"])
        ax.set_title(
            f"NO SNAKE DETECTED\n{result['localization']}",
            fontsize=11,
            fontweight="bold",
            color="#B91C1C",
            pad=10,
        )
        ax.axis("off")
        fig.savefig(buf, format="png", dpi=220, bbox_inches="tight")
        return buf.getvalue()

    fig = Figure(figsize=(14.5, 8.6), facecolor="#FFFFFF")
    FigureCanvasAgg(fig)

    is_ven = result["verdict"] == "VENOMOUS"
    accent = "#B91C1C" if is_ven else "#15614C"
    banner_bg = "#FEF2F2" if is_ven else "#EFFAF5"

    photos = result.get("per_photo") or []
    p = photos[min(max(0, int(photo_idx)), len(photos) - 1)] if photos else None
    orig = p["orig_rgb"] if p else result["orig_rgb"]
    loc = p["localized_rgb"] if p else result["boxed_rgb"]
    crop = p["crop_rgb"] if p else result["crop_rgb"]
    hmap = p["heatmap_rgb"] if p else result["heatmap_rgb"]
    loc_label = p["localization"] if p else result["localization"]

    # Header Banner
    ax_hdr = fig.add_axes([0.03, 0.875, 0.94, 0.095])
    ax_hdr.set_facecolor(banner_bg)
    for sp in ax_hdr.spines.values():
        sp.set_edgecolor(accent)
        sp.set_linewidth(1.4)
    ax_hdr.set_xticks([])
    ax_hdr.set_yticks([])

    photo_note = (
        f"Angle #{p['index']}/{len(photos)}"
        if len(photos) > 1 and p
        else "Single photo"
    )
    ax_hdr.text(
        0.018,
        0.65,
        "VenoScan Clinical Triage Report",
        fontsize=14.5,
        fontweight="bold",
        color="#1A1D1B",
        va="center",
        transform=ax_hdr.transAxes,
    )
    ax_hdr.text(
        0.018,
        0.25,
        f"{result['mode_label']}  |  Cutoff τ* = {result['tau_pct']:.1f}%  |  {photo_note}  |  {result['latency_ms']:.0f} ms",
        fontsize=9.0,
        color="#4B5563",
        va="center",
        transform=ax_hdr.transAxes,
    )
    ax_hdr.text(
        0.982,
        0.64,
        f"VERDICT: {result['verdict']} ({result['risk_pct']:.1f}%)",
        fontsize=14.5,
        fontweight="bold",
        color=accent,
        ha="right",
        va="center",
        transform=ax_hdr.transAxes,
    )
    ax_hdr.text(
        0.982,
        0.25,
        loc_label,
        fontsize=8.8,
        color="#4B5563",
        ha="right",
        va="center",
        transform=ax_hdr.transAxes,
    )

    # Row 1: 4 Uniform Square-Framed Visual Pipeline Panels
    if p and p["status"] == "detected" and p["bg_cut_pct"] >= 2.0:
        step2_sub = f"{p['bg_cut_pct']:.0f}% background removed"
    elif p and p["status"] == "manual_full_frame":
        step2_sub = "Manual override (YOLO skipped)"
    elif p and p["status"] == "detected":
        step2_sub = "Snake fills frame (0% cut)"
    else:
        step2_sub = "Auto full-frame fallback"

    step_specs = [
        (
            _letterbox_square(orig),
            "Step 1: Original Photo",
            f"{p['orig_dims']} px" if p else "",
        ),
        (_letterbox_square(loc), "Step 2: YOLO Localization", step2_sub),
        (
            _letterbox_square(crop),
            "Step 3: Network Input",
            f"{p['crop_dims']} → 384×384" if p else "384×384",
        ),
        (
            _letterbox_square(hmap),
            "Step 4: Ensemble LayerCAM",
            f"{result['verdict']} evidence map",
        ),
    ]
    left0, gap, panel_w, panel_h, row1_y = 0.03, 0.02, 0.22, 0.34, 0.48
    for i, (im_sq, title, sub) in enumerate(step_specs):
        ax = fig.add_axes([left0 + i * (panel_w + gap), row1_y, panel_w, panel_h])
        ax.imshow(im_sq)
        ax.set_title(title, fontsize=10.2, fontweight="bold", color="#1A1D1B", pad=6)
        ax.set_xlabel(sub, fontsize=8.3, color="#5A605C", labelpad=5)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#D1D5DB")
            sp.set_linewidth(1.0)

    # Row 2 Left: Primary Species Profile + Model Telemetry
    ax_info = fig.add_axes([0.03, 0.075, 0.39, 0.34])
    ax_info.set_facecolor("#F9F8F4")
    for sp in ax_info.spines.values():
        sp.set_edgecolor("#DCD9CF")
        sp.set_linewidth(1.1)
    ax_info.set_xticks([])
    ax_info.set_yticks([])

    sp0 = result.get("primary_species")
    tel = result.get("telemetry")
    if sp0:
        ax_info.text(
            0.04,
            0.90,
            "PRIMARY SPECIES IDENTIFICATION",
            fontsize=8.4,
            fontweight="bold",
            color="#5A605C",
            transform=ax_info.transAxes,
        )
        ax_info.text(
            0.04,
            0.77,
            sp0["common_name"],
            fontsize=13.2,
            fontweight="bold",
            color="#1A1D1B",
            transform=ax_info.transAxes,
        )
        ax_info.text(
            0.04,
            0.67,
            sp0["species"],
            fontsize=10.0,
            style="italic",
            color="#4B5563",
            transform=ax_info.transAxes,
        )
        regions_txt = (
            ", ".join(sp0["regions"][:5])
            if sp0.get("regions")
            else "Global / Multi-region"
        )
        ax_info.text(
            0.04,
            0.54,
            f"Family: {sp0['family']}   |   Venom: {sp0['venom_profile']}",
            fontsize=8.6,
            fontweight="bold",
            color=accent,
            transform=ax_info.transAxes,
        )
        ax_info.text(
            0.04,
            0.44,
            f"Observed Range: {regions_txt}",
            fontsize=8.4,
            color="#374151",
            transform=ax_info.transAxes,
        )
        wrapped_note = "\n".join(textwrap.wrap(sp0["note"], width=62)[:3])
        ax_info.text(
            0.04,
            0.35,
            wrapped_note,
            fontsize=8.2,
            color="#1F2937",
            va="top",
            linespacing=1.35,
            transform=ax_info.transAxes,
        )
    if tel:
        ax_info.text(
            0.04,
            0.06,
            f"Ensemble: ConvNeXt-V2 (80%) {tel['convnext_raw_pct']:.1f}% | EffNetV2-M (20%) {tel['effnet_raw_pct']:.1f}% | Species-Head {tel['species_agg_pct']:.1f}%",
            fontsize=7.6,
            fontweight="bold",
            color="#164E42",
            transform=ax_info.transAxes,
        )

    # Row 2 Right: Top-5 Candidate Species Bar Chart (93+ px guaranteed clearance from left card)
    ax_bar = fig.add_axes([0.62, 0.11, 0.35, 0.285])
    top5 = result["top5"]
    sp_labels = []
    for r in top5:
        cn = (
            r["common_name"]
            if len(r["common_name"]) <= 26
            else r["common_name"][:25] + "…"
        )
        bn = r["species"] if len(r["species"]) <= 28 else r["species"][:27] + "…"
        tag = "[V]" if r["venomous"] else "[H]"
        sp_labels.append(f"#{r['rank']} {cn} {tag}\n({bn})")

    probs = [r["prob_pct"] for r in top5]
    cols = ["#B91C1C" if r["venomous"] else "#15614C" for r in top5]
    y_pos = np.arange(len(sp_labels))

    bars = ax_bar.barh(
        y_pos, probs, height=0.62, color=cols, edgecolor="white", alpha=0.92
    )
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(sp_labels, fontsize=8.0, fontweight="bold", color="#1F2937")
    ax_bar.invert_yaxis()
    ax_bar.set_xlim(0, 114)
    ax_bar.set_xticks([0, 20, 40, 60, 80, 100])
    ax_bar.set_xticklabels(["0%", "20%", "40%", "60%", "80%", "100%"], fontsize=8.4)
    ax_bar.set_xlabel(
        "Species Posterior Probability (1,784 Global Classes)",
        fontsize=8.8,
        color="#374151",
    )
    ax_bar.set_title(
        "Top-5 Candidate Species",
        fontsize=10.5,
        fontweight="bold",
        color="#1A1D1B",
        pad=8,
    )
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.grid(True, axis="x", linestyle=":", alpha=0.55)
    for b, val in zip(bars, probs):
        ax_bar.text(
            val + 1.8,
            b.get_y() + b.get_height() / 2,
            f"{val:.1f}%",
            va="center",
            fontsize=8.4,
            fontweight="bold",
            color="#111827",
        )

    fig.text(
        0.5,
        0.022,
        "VenoScan Academic Research Prototype — Decision support only; not a substitute for emergency medical care.",
        ha="center",
        va="center",
        fontsize=8.0,
        color="#6B7280",
    )
    fig.savefig(buf, format="png", dpi=220)
    return buf.getvalue()


def save_triage_card(out_path: Path, result: dict, photo_idx: int = 0) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(render_triage_card_bytes(result, photo_idx=photo_idx))


def main():
    parser = argparse.ArgumentParser(description="VenoScan / VenoScan-Geo CLI Triage")
    parser.add_argument(
        "--images",
        nargs="+",
        type=str,
        default=None,
        help="1–6 photos of the SAME snake.",
    )
    parser.add_argument(
        "--country",
        type=str,
        default=None,
        help="Optional ISO-2 country code (e.g., EG, US, AU, IN).",
    )
    parser.add_argument(
        "--full-frame",
        "--force",
        dest="full_frame",
        action="store_true",
        help="Skip YOLO crop and non-snake check.",
    )
    parser.add_argument(
        "--no-tta",
        action="store_true",
        help="Use Fast 1-View mode instead of 4-View TTA.",
    )
    parser.add_argument(
        "--out", type=str, default=str(config.RESULTS_DIR / "demo_triage_card.png")
    )
    parser.add_argument(
        "--demo-random",
        action="store_true",
        help="Test a random unseen snake from blind test / demo_samples.",
    )
    args = parser.parse_args()

    gt_note = None
    if args.demo_random or not args.images:
        demo_manifest = config.ROOT / "demo_samples" / "manifest.json"
        if config.TEST_CSV.exists() and config.IMAGE_ROOT.exists():
            test_df = pd.read_csv(config.TEST_CSV)
            sample = test_df[test_df["venomous"] == 1].sample(1).iloc[0]
            img_paths = [config.IMAGE_ROOT / sample["image_path"]]
            if args.country is None and pd.notna(sample.get("code")):
                args.country = str(sample["code"])
            gt_note = f"Ground Truth (Blind Test): {sample['binomial_name']} | Venomous={bool(sample['venomous'])} | Country={country_name(sample.get('code', 'N/A'))}"
        elif demo_manifest.exists():
            specimens = json.loads(demo_manifest.read_text(encoding="utf-8"))[
                "specimens"
            ]
            chosen = random.choice(specimens)
            img_paths = [config.ROOT / "demo_samples" / chosen["images"][0]]
            if args.country is None and chosen.get("code"):
                args.country = chosen["code"]
            gt_note = f"Ground Truth (Demo Pack): {chosen['binomial_name']} | Venomous={bool(chosen['venomous'])} | Country={country_name(chosen.get('code', 'N/A'))}"
        else:
            raise FileNotFoundError(
                "No demo pack or test CSV found. Pass --images path/to/snake.jpg."
            )
    else:
        img_paths = [Path(p) for p in args.images]

    rgb_list = []
    for p in img_paths:
        if not p.exists():
            raise FileNotFoundError(f"Image not found: {p}")
        with Image.open(p) as im:
            rgb_list.append(np.asarray(ImageOps.exif_transpose(im).convert("RGB")))

    engine = VenoScanEngine()
    res = engine.predict_images(
        rgb_list,
        country_code=args.country,
        force_full_frame=args.full_frame,
        use_tta=(False if args.no_tta else None),
    )
    save_triage_card(Path(args.out), res)

    print("\n================ VENOSCAN CLINICAL TRIAGE REPORT ================")
    if res["rejected_non_snake"]:
        print(f"STATUS:       {res['verdict']}")
        print(f"DETAILS:      {res['warning']}")
    else:
        sp0 = res["primary_species"]
        print(
            f"Mode:         {res['mode_label']} ({res['n_images']} photo{'s' if res['n_images'] > 1 else ''}, {res['latency_ms']:.0f} ms)"
        )
        print(f"Localization: {res['localization']}")
        print(
            f"Venomous Risk:{res['risk_pct']:6.2f}%  (Clinical Cutoff τ* = {res['tau_pct']:.1f}%)"
        )
        print(f"Verdict:      >>> {res['verdict']} <<<")
        if sp0:
            print(
                f"Primary ID:   {sp0['common_name']} ({sp0['species']}) — {sp0['family']} | {sp0['venom_profile']}"
            )
        print("\nTop-5 Predicted Species:")
        for r in res["top5"]:
            print(
                f"  {r['rank']}. {r['common_name']:32s} ({r['species']:26s}) | {r['prob_pct']:5.2f}% | {'VENOMOUS' if r['venomous'] else 'Harmless'}"
            )
    if gt_note:
        print(f"\n{gt_note}")
    print(f"Saved Visual Triage Card -> {args.out}")


if __name__ == "__main__":
    main()
