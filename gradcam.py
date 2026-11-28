import config  # Initializes zero-trace local .cache paths before other imports

import json

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from pytorch_grad_cam import LayerCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

from dataset import build_transforms, load_box_lookup
from model import BinaryHeadWrapper, create_model

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


class SignedLogitTarget:
    def __init__(self, sign: float = 1.0):
        self.sign = float(sign)

    def __call__(self, model_output: torch.Tensor) -> torch.Tensor:
        return self.sign * model_output.sum()


def short_species(name: str, max_len: int = 23) -> str:
    s = str(name).strip()
    if len(s) <= max_len:
        return s
    parts = s.split()
    if len(parts) >= 2:
        abbr = f"{parts[0][0]}. {' '.join(parts[1:])}"
        return abbr if len(abbr) <= max_len else abbr[: max_len - 1] + "…"
    return s[: max_len - 1] + "…"


def load_exif_rgb(rel_path: str) -> np.ndarray:
    with Image.open(config.IMAGE_ROOT / rel_path) as img:
        return np.asarray(ImageOps.exif_transpose(img).convert("RGB"))


def crop_eval_box(
    img_np: np.ndarray, box: tuple | None
) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:
    if box is None:
        return img_np, None
    x1, y1, x2, y2, conf = box
    if conf < config.YOLO_USE_CONF:
        return img_np, None
    h, w = img_np.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    if bw < 16 or bh < 16:
        return img_np, None
    m = config.CROP_MARGIN_EVAL
    ix1 = max(0, int(round(x1 - m * bw)))
    iy1 = max(0, int(round(y1 - m * bh)))
    ix2 = min(w, int(round(x2 + m * bw)))
    iy2 = min(h, int(round(y2 + m * bh)))
    if (ix2 - ix1) < 16 or (iy2 - iy1) < 16:
        return img_np, None
    return img_np[iy1:iy2, ix1:ix2], (ix1, iy1, ix2, iy2)


def load_cam_engine(exp_name: str, num_species: int):
    ckpt_path = config.CHECKPOINTS_DIR / exp_name / "best.pt"
    ckpt = torch.load(ckpt_path, map_location=config.DEVICE, weights_only=False)
    exp_cfg = ckpt["exp_cfg"]
    mean, std = tuple(ckpt["mean"]), tuple(ckpt["std"])

    model, _, _ = create_model(
        arch=exp_cfg["arch"],
        num_species=num_species,
        dual_head=exp_cfg["dual_head"],
        pretrained=False,
        grad_checkpointing=False,
    )
    model.load_state_dict(ckpt.get("ema_state") or ckpt["model_state"])
    model = model.to(config.DEVICE).float().eval()

    # Stage-3 (24x24) for ConvNeXt-V2 eliminates FCMAE Stage-4 corner-sink artifacts
    if exp_cfg["arch"].startswith("convnext"):
        target_layer = model.backbone.stages[-2].blocks[-1]
    elif hasattr(model.backbone, "bn2"):
        target_layer = model.backbone.bn2
    else:
        target_layer = model.backbone.conv_head

    wrapper = BinaryHeadWrapper(model).to(config.DEVICE).float().eval()
    tf = build_transforms(exp_cfg["img_size"], mean, std, is_train=False)
    return wrapper, target_layer, tf, int(exp_cfg["img_size"])


def run_cam(
    wrapper: torch.nn.Module,
    target_layer: torch.nn.Module,
    img_np: np.ndarray,
    tf,
    img_size: int,
    target_sign: float = 1.0,
) -> tuple[np.ndarray, float]:
    tensor = tf(image=img_np)["image"].unsqueeze(0).to(config.DEVICE).float()
    with torch.no_grad():
        prob = float(torch.sigmoid(wrapper(tensor).squeeze()).item())

    cam = LayerCAM(model=wrapper, target_layers=[target_layer])
    try:
        with torch.enable_grad():
            gcam = cam(input_tensor=tensor, targets=[SignedLogitTarget(target_sign)])[0]
    finally:
        cam.activations_and_grads.release()
        wrapper.zero_grad(set_to_none=True)

    rgb = (
        cv2.resize(img_np, (img_size, img_size), interpolation=cv2.INTER_AREA).astype(
            np.float32
        )
        / 255.0
    )
    overlay = show_cam_on_image(rgb, gcam, use_rgb=True, image_weight=0.52)
    return overlay, prob


def draw_box_on_rgb(
    img_np: np.ndarray, rect: tuple[int, int, int, int] | None
) -> np.ndarray:
    vis = img_np.copy()
    if rect is not None:
        ix1, iy1, ix2, iy2 = rect
        cv2.rectangle(
            vis,
            (ix1, iy1),
            (ix2, iy2),
            (16, 185, 129),
            thickness=max(2, min(vis.shape[:2]) // 110),
        )
    return vis


def pick_clear_examples(
    pred_df: pd.DataFrame, box_lookup: dict, is_ven: int, k: int = 2
) -> list[tuple]:
    sub = pred_df[
        (pred_df["venomous"] == is_ven) & (pred_df["pred_vis"] == is_ven)
    ].copy()
    sub = sub.sort_values("prob_vis", ascending=(is_ven == 0))
    picked, seen = [], set()

    for row in sub.itertuples():
        if row.binomial_name in seen:
            continue
        b = box_lookup.get(row.image_path)
        if b is None or b[4] < 0.45:
            continue
        img_np = load_exif_rgb(row.image_path)
        h, w = img_np.shape[:2]
        ratio = ((b[2] - b[0]) * (b[3] - b[1])) / max(1.0, float(h * w))
        if 0.12 <= ratio <= 0.52:
            seen.add(row.binomial_name)
            picked.append((row, ratio))
            if len(picked) == k:
                return picked

    for row in sub.itertuples():
        if row.binomial_name in seen:
            continue
        seen.add(row.binomial_name)
        picked.append((row, 0.50))
        if len(picked) == k:
            break
    return picked


def main():
    fig_dir = config.RESULTS_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    with open(config.SPECIES_MAP_JSON, "r", encoding="utf-8") as f:
        species_map = json.load(f)
    num_species = int(species_map["num_species"])

    pred_df = pd.read_csv(config.RESULTS_DIR / "test_predictions_ensemble.csv")
    box_lookup = load_box_lookup(config.BOXES_CSV)

    print(
        "Loading Exp 3 (Raw), Exp 6b (ConvNeXt-V2-Base 384), and Exp 7b (EfficientNetV2-M 384)..."
    )
    w_raw, l_raw, tf_raw, sz_raw = load_cam_engine(
        "exp3_convnextv2_tiny_raw", num_species
    )
    w_cnx, l_cnx, tf_cnx, sz_cnx = load_cam_engine(
        "exp6_convnextv2_base_384", num_species
    )
    w_eff, l_eff, tf_eff, sz_eff = load_cam_engine("exp7_effnetv2_m_384", num_species)

    # ==================== FIG 10: Clean Non-Overlapping 4x5 Grid (LayerCAM) ====================
    samples = pick_clear_examples(
        pred_df, box_lookup, is_ven=1, k=2
    ) + pick_clear_examples(pred_df, box_lookup, is_ven=0, k=2)
    fig, axes = plt.subplots(len(samples), 5, figsize=(20.0, 17.0))
    fig.subplots_adjust(
        left=0.08, right=0.99, top=0.90, bottom=0.04, hspace=0.30, wspace=0.10
    )

    headers = [
        "1. Real Field Photo\n+ YOLOv8m-oiv7 Box",
        "2. Real Localized Crop\n(384×384 Input)",
        "3. Exp 3 (Raw, Uncropped)\nLayerCAM",
        "4. ConvNeXt-V2-Base (80%)\nStage-3 LayerCAM",
        "5. EfficientNetV2-M (20%)\nLayerCAM",
    ]
    for c_idx, title in enumerate(headers):
        axes[0, c_idx].set_title(title, fontsize=11.0, fontweight="bold", pad=12)

    for r_idx, (row, ratio) in enumerate(samples):
        img_np = load_exif_rgb(row.image_path)
        crop_np, rect = crop_eval_box(img_np, box_lookup.get(row.image_path))
        boxed_vis = draw_box_on_rgb(img_np, rect)
        crop_disp = cv2.resize(crop_np, (sz_cnx, sz_cnx), interpolation=cv2.INTER_AREA)

        sign = 1.0 if row.venomous == 1 else -1.0
        ov_raw, p_raw = run_cam(w_raw, l_raw, img_np, tf_raw, sz_raw, target_sign=sign)
        ov_cnx, p_cnx = run_cam(w_cnx, l_cnx, crop_np, tf_cnx, sz_cnx, target_sign=sign)
        ov_eff, p_eff = run_cam(w_eff, l_eff, crop_np, tf_eff, sz_eff, target_sign=sign)

        tag = "VENOMOUS" if row.venomous == 1 else "HARMLESS"
        accent = "#C0392B" if row.venomous == 1 else "#008080"

        axes[r_idx, 0].imshow(boxed_vis)
        axes[r_idx, 0].set_ylabel(
            f"{short_species(row.binomial_name, 22)}\n(True: {tag})\nBG Cut: {(1 - ratio) * 100:.0f}%",
            fontsize=9.4,
            fontweight="bold",
            color=accent,
            labelpad=8,
        )
        axes[r_idx, 1].imshow(crop_disp)
        axes[r_idx, 1].set_xlabel(
            f"VenoScan={row.prob_vis:.3f} | Geo={row.prob_geo:.3f}",
            fontsize=8.8,
            fontweight="bold",
            labelpad=6,
        )
        axes[r_idx, 2].imshow(ov_raw)
        axes[r_idx, 2].set_xlabel(
            f"Raw Binary P(V) = {p_raw:.3f}", fontsize=8.8, labelpad=6
        )
        axes[r_idx, 3].imshow(ov_cnx)
        axes[r_idx, 3].set_xlabel(
            f"ConvNeXt-V2 P(V) = {p_cnx:.3f}",
            fontsize=8.8,
            fontweight="bold",
            color="#1B365D",
            labelpad=6,
        )
        axes[r_idx, 4].imshow(ov_eff)
        axes[r_idx, 4].set_xlabel(
            f"EffNetV2-M P(V) = {p_eff:.3f}",
            fontsize=8.8,
            fontweight="bold",
            color="#008080",
            labelpad=6,
        )

        for c_idx in range(5):
            axes[r_idx, c_idx].set_xticks([])
            axes[r_idx, c_idx].set_yticks([])

    fig.suptitle(
        "Explainability Analysis (LayerCAM): Real Snake Images vs. Uncropped Baseline & VenoScan Dual-Backbone Attention",
        fontsize=14.5,
        fontweight="bold",
        y=0.965,
    )
    plt.savefig(fig_dir / "fig10_gradcam_raw_vs_crop.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ==================== FIG 11: Zero-Overlap Failure Analysis (LayerCAM) ====================
    fns = (
        pred_df[(pred_df["venomous"] == 1) & (pred_df["pred_vis"] == 0)]
        .sort_values("prob_vis", ascending=True)
        .drop_duplicates("binomial_name")
        .head(3)
    )
    fps = (
        pred_df[(pred_df["venomous"] == 0) & (pred_df["pred_vis"] == 1)]
        .sort_values("prob_vis", ascending=False)
        .drop_duplicates("binomial_name")
        .head(3)
    )

    fig, axes = plt.subplots(2, 6, figsize=(21.0, 10.8))
    fig.subplots_adjust(
        left=0.02, right=0.98, top=0.84, bottom=0.06, hspace=0.52, wspace=0.14
    )

    groups = [
        (
            0,
            fns,
            "#C0392B",
            "FN",
            -1.0,
        ),  # Missed venomous: show what drove the mistaken Harmless score
        (
            1,
            fps,
            "#D97706",
            "FP",
            1.0,
        ),  # False alarm mimic: show what drove the mistaken Venomous score
    ]

    for r_idx, sub_df, accent, kind, sign in groups:
        for k, row in enumerate(sub_df.itertuples()):
            img_np = load_exif_rgb(row.image_path)
            crop_np, _ = crop_eval_box(img_np, box_lookup.get(row.image_path))
            crop_disp = cv2.resize(
                crop_np, (sz_cnx, sz_cnx), interpolation=cv2.INTER_AREA
            )
            overlay, _ = run_cam(
                w_cnx, l_cnx, crop_np, tf_cnx, sz_cnx, target_sign=sign
            )

            ax_real = axes[r_idx, 2 * k]
            ax_cam = axes[r_idx, 2 * k + 1]

            ax_real.imshow(crop_disp)
            ax_real.set_title(
                f"{kind} #{k + 1} — Real Image\nTrue: {short_species(row.binomial_name)}",
                fontsize=9.2,
                fontweight="bold",
                color=accent,
                pad=7,
            )
            ax_real.set_xlabel(
                f"Country: {row.code} | Ground Truth: {'Venomous' if row.venomous else 'Harmless'}",
                fontsize=8.3,
                labelpad=6,
            )

            ax_cam.imshow(overlay)
            ax_cam.set_title(
                f"LayerCAM Attention\nPred: {short_species(row.pred_species_vis)}",
                fontsize=9.2,
                fontweight="bold",
                color="#1F2937",
                pad=7,
            )
            ax_cam.set_xlabel(
                f"VenoScan={row.prob_vis:.3f} | Geo={row.prob_geo:.3f}",
                fontsize=8.4,
                fontweight="bold",
                color="#111827",
                labelpad=6,
            )

            for ax in (ax_real, ax_cam):
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(True)
                    sp.set_edgecolor(accent)
                    sp.set_linewidth(2.0)

    fig.text(
        0.5,
        0.96,
        "Error & Failure-Mode Analysis: Real Snake Image Paired with LayerCAM Attention (Blind Test Set)",
        ha="center",
        va="center",
        fontsize=15,
        fontweight="bold",
        color="#111827",
    )
    fig.text(
        0.5,
        0.905,
        "A. Hardest False Negatives — Missed Venomous Snakes (Highest Clinical Risk)",
        ha="center",
        va="center",
        fontsize=11.5,
        fontweight="bold",
        color="#C0392B",
    )
    fig.add_artist(
        mlines.Line2D(
            [0.02, 0.98],
            [0.478, 0.478],
            color="#CBD5E1",
            linewidth=1.4,
            linestyle="--",
            transform=fig.transFigure,
        )
    )
    fig.text(
        0.5,
        0.445,
        "B. Nominal MIVS = 0 Specimens Flagged as Venomous (Taxonomic & Non-MIVS Edge Cases)",
        ha="center",
        va="center",
        fontsize=11.5,
        fontweight="bold",
        color="#B45309",
    )

    plt.savefig(
        fig_dir / "fig11_failure_analysis_grid.png", dpi=300, bbox_inches="tight"
    )
    plt.close(fig)

    print(f"Saved sink-free LayerCAM figures (fig10 & fig11, 300 DPI) in: {fig_dir}")


if __name__ == "__main__":
    main()
