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


FAILURE_BADGES = {
    "Austrelaps labialis": "Habitat Occlusion",
    "Trimeresurus albolabris": "Small / Shadow Clutter",
    "Atractaspis bibronii": "Burrowing Convergence",
    "Craspedocephalus rubeus": "WHO Synonym (T. rubeus)",
    "Micrurus diutius": "Non-MIVS Coral Snake",
    "Trimeresurus sabahi": "Non-MIVS Pit Viper",
}


def short_species(name: str, max_len: int = 23) -> str:
    s = str(name).strip()
    if len(s) <= max_len:
        return s
    parts = s.split()
    if len(parts) >= 2:
        abbr = f"{parts[0][0]}. {' '.join(parts[1:])}"
        return abbr if len(abbr) <= max_len else abbr[: max_len - 1] + "\u2026"
    return s[: max_len - 1] + "\u2026"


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
) -> tuple[np.ndarray, float, np.ndarray]:
    tensor = tf(image=img_np)["image"].unsqueeze(0).to(config.DEVICE).float()
    with torch.no_grad():
        prob = float(torch.sigmoid(wrapper(tensor).squeeze()).item())

    cam = LayerCAM(model=wrapper, target_layers=[target_layer])
    try:
        with torch.enable_grad():
            gcam = np.nan_to_num(
                cam(input_tensor=tensor, targets=[SignedLogitTarget(target_sign)])[0],
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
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
    return overlay, prob, gcam


def run_ensemble_cam(
    wrap6: torch.nn.Module,
    layer6: torch.nn.Module,
    tf6,
    sz6: int,
    wrap7: torch.nn.Module,
    layer7: torch.nn.Module,
    tf7,
    crop_rgb: np.ndarray,
    target_sign: float = 1.0,
) -> np.ndarray:
    """Replicates predict.py's exact 65/35 Signed Dual-Backbone LayerCAM blending & hook cleanup."""
    target = [SignedLogitTarget(sign=target_sign)]
    x6 = tf6(image=crop_rgb)["image"].unsqueeze(0).to(config.DEVICE).float()

    cam6 = LayerCAM(model=wrap6, target_layers=[layer6])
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
        wrap6.zero_grad(set_to_none=True)

    x7 = tf7(image=crop_rgb)["image"].unsqueeze(0).to(config.DEVICE).float()
    cam7 = LayerCAM(model=wrap7, target_layers=[layer7])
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
        wrap7.zero_grad(set_to_none=True)

    if g7.shape != g6.shape:
        g7 = cv2.resize(g7, (g6.shape[1], g6.shape[0]), interpolation=cv2.INTER_LINEAR)
    blended = (0.65 * g6 + 0.35 * g7).astype(np.float32)

    b_min, b_max = float(blended.min()), float(blended.max())
    if b_max - b_min > 1e-6:
        blended = (blended - b_min) / (b_max - b_min)
    else:
        blended = np.zeros_like(blended, dtype=np.float32)

    crop_384 = cv2.resize(crop_rgb, (sz6, sz6), interpolation=cv2.INTER_AREA)
    heatmap_rgb = show_cam_on_image(
        crop_384.astype(np.float32) / 255.0,
        blended,
        use_rgb=True,
        image_weight=0.52,
    )
    return heatmap_rgb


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

    # ==================== FIG 10: Clean Non-Overlapping 4x6 Grid (LayerCAM + 65/35 Blended Ensemble) ====================
    samples = pick_clear_examples(
        pred_df, box_lookup, is_ven=1, k=2
    ) + pick_clear_examples(pred_df, box_lookup, is_ven=0, k=2)
    fig, axes = plt.subplots(len(samples), 6, figsize=(23.2, 16.6))
    fig.subplots_adjust(
        left=0.075, right=0.99, top=0.90, bottom=0.04, hspace=0.31, wspace=0.10
    )

    headers = [
        "1. Real Field Photo\n+ YOLOv8m-oiv7 Box",
        "2. Real Localized Crop\n(384\u00d7384 Input)",
        "3. Exp 3 (Raw, Uncropped)\nLayerCAM",
        "4. ConvNeXt-V2-Base (80%)\nStage-3 LayerCAM",
        "5. EfficientNetV2-M (20%)\nbn2 LayerCAM",
        "6. VenoScan Blended Ensemble\nLayerCAM (65% CNX2 + 35% EffV2)",
    ]
    for c_idx, title in enumerate(headers):
        hdr_col = "#047857" if c_idx == 5 else "#111827"
        axes[0, c_idx].set_title(
            title, fontsize=10.6, fontweight="bold", color=hdr_col, pad=12
        )

    for r_idx, (row, ratio) in enumerate(samples):
        img_np = load_exif_rgb(row.image_path)
        box_entry = box_lookup.get(row.image_path)
        crop_np, rect = crop_eval_box(img_np, box_entry)
        boxed_vis = draw_box_on_rgb(img_np, rect)
        crop_disp = cv2.resize(crop_np, (sz_cnx, sz_cnx), interpolation=cv2.INTER_AREA)

        sign = 1.0 if row.venomous == 1 else -1.0
        ov_raw, p_raw, _ = run_cam(w_raw, l_raw, img_np, tf_raw, sz_raw, target_sign=sign)
        ov_cnx, p_cnx, _ = run_cam(w_cnx, l_cnx, crop_np, tf_cnx, sz_cnx, target_sign=sign)
        ov_eff, p_eff, _ = run_cam(w_eff, l_eff, crop_np, tf_eff, sz_eff, target_sign=sign)
        ov_ens = run_ensemble_cam(
            w_cnx, l_cnx, tf_cnx, sz_cnx, w_eff, l_eff, tf_eff, crop_np, target_sign=sign
        )

        tag = "VENOMOUS" if row.venomous == 1 else "HARMLESS"
        accent = "#C0392B" if row.venomous == 1 else "#008080"
        yolo_conf = box_entry[4] if box_entry is not None else 0.0

        axes[r_idx, 0].imshow(boxed_vis)
        axes[r_idx, 0].set_ylabel(
            f"{short_species(row.binomial_name, 22)}\n(True: {tag})\nBG Cut: {(1 - ratio) * 100:.0f}%",
            fontsize=9.3,
            fontweight="bold",
            color=accent,
            labelpad=8,
        )
        axes[r_idx, 1].imshow(crop_disp)
        axes[r_idx, 1].set_xlabel(
            f"YOLO conf = {yolo_conf:.2f} (+15% margin)",
            fontsize=8.6,
            fontweight="bold",
            color="#374151",
            labelpad=6,
        )
        axes[r_idx, 2].imshow(ov_raw)
        axes[r_idx, 2].set_xlabel(
            f"Raw Binary P(V) = {p_raw:.3f}", fontsize=8.6, labelpad=6
        )
        axes[r_idx, 3].imshow(ov_cnx)
        axes[r_idx, 3].set_xlabel(
            f"ConvNeXt-V2 P(V) = {p_cnx:.3f}",
            fontsize=8.6,
            fontweight="bold",
            color="#1B365D",
            labelpad=6,
        )
        axes[r_idx, 4].imshow(ov_eff)
        axes[r_idx, 4].set_xlabel(
            f"EffNetV2-M P(V) = {p_eff:.3f}",
            fontsize=8.6,
            fontweight="bold",
            color="#008080",
            labelpad=6,
        )
        axes[r_idx, 5].imshow(ov_ens)
        axes[r_idx, 5].set_xlabel(
            f"VenoScan={row.prob_vis:.3f} | Geo={row.prob_geo:.3f}",
            fontsize=8.7,
            fontweight="bold",
            color="#047857",
            labelpad=6,
        )

        for c_idx in range(6):
            axes[r_idx, c_idx].set_xticks([])
            axes[r_idx, c_idx].set_yticks([])
            if c_idx == 5:
                for sp in axes[r_idx, c_idx].spines.values():
                    sp.set_visible(True)
                    sp.set_edgecolor("#047857")
                    sp.set_linewidth(2.0)

    fig.suptitle(
        "Explainability Analysis (Signed LayerCAM): Uncropped Baseline vs. Individual Backbones & 65/35 Blended VenoScan Ensemble",
        fontsize=14.4,
        fontweight="bold",
        y=0.965,
    )
    plt.savefig(fig_dir / "fig10_gradcam_raw_vs_crop.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ==================== FIG 11: Zero-Overlap Failure Analysis (Blended 65/35 Ensemble LayerCAM) ====================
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

    fig, axes = plt.subplots(2, 6, figsize=(21.6, 11.2))
    fig.subplots_adjust(
        left=0.02, right=0.98, top=0.825, bottom=0.06, hspace=0.54, wspace=0.14
    )

    groups = [
        (
            0,
            fns,
            "#C0392B",
            "FN",
            -1.0,
        ),  # Missed venomous: verdict-signed (-logit) Ensemble LayerCAM
        (
            1,
            fps,
            "#D97706",
            "FP",
            1.0,
        ),  # Flagged venomous: verdict-signed (+logit) Ensemble LayerCAM
    ]

    for r_idx, sub_df, accent, kind, sign in groups:
        for k, row in enumerate(sub_df.itertuples()):
            img_np = load_exif_rgb(row.image_path)
            crop_np, _ = crop_eval_box(img_np, box_lookup.get(row.image_path))
            crop_disp = cv2.resize(
                crop_np, (sz_cnx, sz_cnx), interpolation=cv2.INTER_AREA
            )
            overlay = run_ensemble_cam(
                w_cnx,
                l_cnx,
                tf_cnx,
                sz_cnx,
                w_eff,
                l_eff,
                tf_eff,
                crop_np,
                target_sign=sign,
            )

            ax_real = axes[r_idx, 2 * k]
            ax_cam = axes[r_idx, 2 * k + 1]

            ax_real.imshow(crop_disp)
            badge_txt = FAILURE_BADGES.get(str(row.binomial_name).strip())
            if badge_txt:
                ax_real.text(
                    0.035,
                    0.955,
                    badge_txt,
                    transform=ax_real.transAxes,
                    ha="left",
                    va="top",
                    fontsize=7.7,
                    fontweight="bold",
                    color=accent,
                    bbox=dict(
                        boxstyle="round,pad=0.24",
                        facecolor="white",
                        edgecolor=accent,
                        lw=1.2,
                        alpha=0.94,
                    ),
                    zorder=6,
                )

            ax_real.set_title(
                f"{kind} #{k + 1} \u2014 Real Image\nTrue: {short_species(row.binomial_name)}",
                fontsize=9.2,
                fontweight="bold",
                color=accent,
                pad=7,
            )
            ax_real.set_xlabel(
                f"Country: {row.code} | WHO MIVS: {'Venomous (1)' if row.venomous else 'Harmless (0)'}",
                fontsize=8.2,
                labelpad=6,
            )

            ax_cam.imshow(overlay)
            ax_cam.set_title(
                f"65/35 Ensemble LayerCAM\nPred: {short_species(row.pred_species_vis)}",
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
        0.962,
        "Forensic Error & Failure-Mode Analysis Paired with Verdict-Signed 65/35 Ensemble LayerCAM (Blind Test Set)",
        ha="center",
        va="center",
        fontsize=14.6,
        fontweight="bold",
        color="#111827",
    )
    fig.text(
        0.5,
        0.930,
        "Attention maps display live VenoScan 65% ConvNeXt-V2 Stage-3 + 35% EffNetV2-M bn2 Verdict-Signed LayerCAM (\u2212logit for FN, +logit for FP)",
        ha="center",
        va="center",
        fontsize=9.8,
        color="#4B5563",
    )
    fig.text(
        0.5,
        0.890,
        "A. Hardest False Negatives \u2014 Missed Venomous Snakes (Highest Clinical Risk)",
        ha="center",
        va="center",
        fontsize=11.5,
        fontweight="bold",
        color="#C0392B",
    )
    fig.add_artist(
        mlines.Line2D(
            [0.02, 0.98],
            [0.468, 0.468],
            color="#CBD5E1",
            linewidth=1.4,
            linestyle="--",
            transform=fig.transFigure,
        )
    )
    fig.text(
        0.5,
        0.436,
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

    print(f"Saved sink-free 65/35 Ensemble LayerCAM figures (fig10 & fig11, 300 DPI) in: {fig_dir}")


if __name__ == "__main__":
    main()
