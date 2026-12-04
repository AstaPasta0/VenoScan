import config  # Initializes portable paths & local .cache/ first

import os

os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import argparse
import contextlib
import json
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.optimize import minimize
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

import config
from dataset import SnakeDataset, build_transforms, load_box_lookup, worker_init_fn
from model import create_model

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#CCCCCC",
        "legend.framealpha": 0.92,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)

PALETTE = {
    "slate": "#5C6B73",
    "blue": "#1F77B4",
    "teal": "#008080",
    "amber": "#E69F00",
    "purple": "#7B4F9D",
    "green": "#1B9E77",
    "crimson": "#C0392B",
    "navy": "#1B365D",
}

ALL_EXPS = [
    "exp1_custom_cnn",
    "exp2_resnet50",
    "exp3_convnextv2_tiny_raw",
    "exp4_convnextv2_tiny_crop",
    "exp5_convnextv2_tiny_dual",
    "exp6_convnextv2_base_224",
    "exp6_convnextv2_base_384",
    "exp7_effnetv2_m_224",
    "exp7_effnetv2_m_384",
]

ENSEMBLE_EXPS = ("exp6_convnextv2_base_384", "exp7_effnetv2_m_384")

PRETTY_NAMES = {
    "exp1_custom_cnn": "Exp 1: Custom 5-Block CNN (Scratch)",
    "exp2_resnet50": "Exp 2: ResNet-50 (Raw, Binary)",
    "exp3_convnextv2_tiny_raw": "Exp 3: ConvNeXt-V2-Tiny (Raw, Binary)",
    "exp4_convnextv2_tiny_crop": "Exp 4: ConvNeXt-V2-Tiny (YOLO Boxes)",
    "exp5_convnextv2_tiny_dual": "Exp 5: ConvNeXt-V2-Tiny (Dual-Head + GeM)",
    "exp6_convnextv2_base_224": "Exp 6a: ConvNeXt-V2-Base (224px)",
    "exp6_convnextv2_base_384": "Exp 6b: ConvNeXt-V2-Base (384px + TTA)",
    "exp7_effnetv2_m_224": "Exp 7a: EfficientNetV2-M (224px)",
    "exp7_effnetv2_m_384": "Exp 7b: EfficientNetV2-M (384px + TTA)",
}

NAME_VENOSCAN = "VenoScan (80/20 Visual Ensemble)"
NAME_VENOSCAN_GEO = "VenoScan-Geo (Ensemble + Country)"


def df_to_markdown(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    rows = [[str(v) for v in row] for row in df.itertuples(index=False)]
    widths = [
        max(len(cols[i]), max((len(r[i]) for r in rows), default=0))
        for i in range(len(cols))
    ]
    header = (
        "| " + " | ".join(cols[i].ljust(widths[i]) for i in range(len(cols))) + " |"
    )
    sep = "| " + " | ".join("-" * widths[i] for i in range(len(cols))) + " |"
    body = [
        "| " + " | ".join(r[i].ljust(widths[i]) for i in range(len(cols))) + " |"
        for r in rows
    ]
    return "\n".join([header, sep] + body)


def df_to_latex(df: pd.DataFrame) -> str:
    def esc(s: str) -> str:
        return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")

    cols = [esc(c) for c in df.columns]
    align = "ll" + "r" * (len(cols) - 2)
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        rf"\begin{{tabular}}{{{align}}}",
        r"\toprule",
        " & ".join(cols) + r" \\",
        r"\midrule",
    ]
    for row in df.itertuples(index=False):
        lines.append(" & ".join(esc(v) for v in row) + r" \\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Ablation and VenoScan / VenoScan-Geo evaluation on the blind official SnakeCLEF 2023 test split (14,117 images / 7,816 observations). Calibration parameters and optimal clinical thresholds ($\tau^*$) were fit strictly on the validation set.}",
            r"\label{tab:ablation_test}",
            r"\end{table*}",
        ]
    )
    return "\n".join(lines)


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x))


def safe_logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if mask.any():
            acc = y_true[mask].mean()
            conf = probs[mask].mean()
            ece += (mask.sum() / n) * abs(acc - conf)
    return float(ece)


def forward_with_tta(model: torch.nn.Module, x: torch.Tensor, use_tta: bool):
    with (torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=config.USE_BF16) if config.DEVICE == "cuda" else contextlib.nullcontext()):
        out0 = model(x)
        if not use_tta:
            sp0 = (
                out0["species_logit"].float()
                if out0["species_logit"] is not None
                else None
            )
            return out0["bin_logit"].float(), sp0

        # 4-view GPU TTA: original, hflip, 90% center zoom, 90% center zoom + hflip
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


@torch.inference_mode()
def run_inference_split(
    exp_name: str,
    split_name: str,
    df: pd.DataFrame,
    box_lookup: dict,
    num_species: int,
    venomous_mask_np: np.ndarray,
    preds_dir: Path,
    use_tta: bool,
    save_full_sp_logits: bool,
    force: bool = False,
) -> dict:
    cache_path = preds_dir / f"{exp_name}_{split_name}.npz"
    if cache_path.exists() and not force:
        try:
            loaded = np.load(cache_path)
            data = {k: loaded[k] for k in loaded.files}
            has_len = "bin_logit" in data and len(data["bin_logit"]) == len(df)
            has_sp = (not save_full_sp_logits) or (
                "sp_logits" in data and len(data["sp_logits"]) == len(df)
            )
            if has_len and has_sp:
                return data
        except Exception:
            pass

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
    state = ckpt.get("ema_state") or ckpt["model_state"]
    model.load_state_dict(state)
    model = model.to(config.DEVICE).eval()

    tf = build_transforms(exp_cfg["img_size"], mean, std, is_train=False)
    ds = SnakeDataset(
        df,
        config.IMAGE_ROOT,
        tf,
        exp_cfg["use_crops"],
        box_lookup if exp_cfg["use_crops"] else None,
        is_train=False,
    )
    bs = 32 if exp_cfg["img_size"] >= 384 else 64
    loader = DataLoader(
        ds,
        batch_size=bs,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY,
        worker_init_fn=worker_init_fn,
    )

    ven_mask_t = torch.tensor(
        venomous_mask_np, dtype=torch.float32, device=config.DEVICE
    )
    bin_list, p_agg_list, top1_list, top5_list, sp_full_list = [], [], [], [], []

    tag = f"{exp_name} [{split_name}{'+TTA4' if use_tta else ''}]"
    for x, _, _ in tqdm(loader, desc=tag, leave=False, dynamic_ncols=True):
        x = x.to(config.DEVICE, non_blocking=True)
        b_log, s_log = forward_with_tta(model, x, use_tta=use_tta)
        bin_list.append(b_log.cpu().numpy().astype(np.float32))

        if s_log is not None:
            p_sp = torch.softmax(s_log, dim=-1)
            p_agg = (p_sp * ven_mask_t).sum(dim=-1)
            p_agg_list.append(p_agg.cpu().numpy().astype(np.float32))

            top5 = torch.topk(s_log, k=5, dim=-1).indices.cpu().numpy().astype(np.int32)
            top1_list.append(top5[:, 0])
            top5_list.append(top5)

            if save_full_sp_logits:
                sp_full_list.append(s_log.cpu().numpy().astype(np.float16))

    out = {"bin_logit": np.concatenate(bin_list)}
    if p_agg_list:
        out["p_agg"] = np.concatenate(p_agg_list)
        out["sp_top1"] = np.concatenate(top1_list)
        out["sp_top5"] = np.concatenate(top5_list, axis=0)
    if sp_full_list:
        out["sp_logits"] = np.concatenate(sp_full_list, axis=0)

    np.savez(cache_path, **out)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def fit_single_head_calibrator(bin_logit: np.ndarray, y: np.ndarray) -> dict:
    def nll(params):
        a, b = params
        z = a * bin_logit + b
        return float(np.mean(np.logaddexp(0.0, z) - y * z))

    res = minimize(
        nll, x0=[1.0, 0.0], method="L-BFGS-B", bounds=[(0.05, 10.0), (-6.0, 6.0)]
    )
    return {"a": float(res.x[0]), "b": float(res.x[1])}


def apply_single_head_calibrator(bin_logit: np.ndarray, cal: dict) -> np.ndarray:
    return sigmoid_np(cal["a"] * bin_logit + cal["b"])


def fit_dual_head_calibrator(
    bin_logit: np.ndarray, p_agg: np.ndarray, y: np.ndarray
) -> dict:
    agg_logit = safe_logit(p_agg)

    def nll(params):
        w_b, w_a, b = params
        z = w_b * bin_logit + w_a * agg_logit + b
        return float(np.mean(np.logaddexp(0.0, z) - y * z))

    res = minimize(
        nll,
        x0=[0.5, 0.5, 0.0],
        method="L-BFGS-B",
        bounds=[(0.0, 10.0), (0.0, 10.0), (-6.0, 6.0)],
    )
    return {"w_bin": float(res.x[0]), "w_agg": float(res.x[1]), "b": float(res.x[2])}


def apply_dual_head_calibrator(
    bin_logit: np.ndarray, p_agg: np.ndarray, cal: dict
) -> np.ndarray:
    return sigmoid_np(
        cal["w_bin"] * bin_logit + cal["w_agg"] * safe_logit(p_agg) + cal["b"]
    )


def find_optimal_clinical_threshold(
    y_true: np.ndarray, probs: np.ndarray
) -> tuple[float, float]:
    best_tau, best_cost = 0.5, float("inf")
    for tau in np.linspace(0.05, 0.95, 181):
        preds = (probs >= tau).astype(int)
        fn = int(((y_true == 1) & (preds == 0)).sum())
        fp = int(((y_true == 0) & (preds == 1)).sum())
        cost = config.FN_COST * fn + config.FP_COST * fp
        if cost < best_cost:
            best_cost = cost
            best_tau = float(tau)
    return round(best_tau, 4), best_cost


def compute_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    tau: float,
    y_sp: np.ndarray | None = None,
    sp_top1: np.ndarray | None = None,
    sp_top5: np.ndarray | None = None,
) -> dict:
    preds = (probs >= tau).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    cost_1k = 1000.0 * (config.FN_COST * fn + config.FP_COST * fp) / max(1, len(y_true))

    res = {
        "tau": round(float(tau), 4),
        "acc": round(float(accuracy_score(y_true, preds)) * 100.0, 2),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "precision": round(
            float(precision_score(y_true, preds, zero_division=0)) * 100.0, 2
        ),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)) * 100.0, 2),
        "specificity": round(float(tn / max(1, tn + fp)) * 100.0, 2),
        "fn": int(fn),
        "fp": int(fp),
        "cost_per_1k": round(float(cost_1k), 2),
        "ece": round(compute_ece(y_true, probs), 4),
        "brier": round(float(brier_score_loss(y_true, probs)), 4),
        "sp_top1": None,
        "sp_top5": None,
    }
    if y_sp is not None and sp_top1 is not None:
        valid = y_sp >= 0
        if valid.any():
            res["sp_top1"] = round(
                float((sp_top1[valid] == y_sp[valid]).mean()) * 100.0, 2
            )
            if sp_top5 is not None:
                hits5 = (sp_top5[valid] == y_sp[valid, None]).any(axis=1)
                res["sp_top5"] = round(float(hits5.mean()) * 100.0, 2)
    return res


def build_country_log_priors(
    train_df: pd.DataFrame, num_species: int, smoothing: float = 2.0
) -> dict[str, np.ndarray]:
    codes = train_df["code"].fillna("UNKNOWN").astype(str).str.strip().str.upper()
    sp = train_df["species_idx"].to_numpy(dtype=np.int64)
    valid_mask = (~codes.isin(["UNKNOWN", "", "NAN", "NONE"])) & (sp >= 0)

    known_codes = sorted(codes[valid_mask].unique().tolist())
    code_to_col = {c: i for i, c in enumerate(known_codes)}
    n_c = len(known_codes)

    counts = np.zeros((num_species, n_c), dtype=np.float64)
    for s_val, c_val in zip(sp[valid_mask], codes[valid_mask]):
        counts[s_val, code_to_col[c_val]] += 1.0

    sp_totals = counts.sum(axis=1, keepdims=True)
    country_freq = counts.sum(axis=0, keepdims=True) / max(1.0, counts.sum())

    p_c_given_s = (counts + smoothing * country_freq) / (sp_totals + smoothing)
    log_p = np.log(np.clip(p_c_given_s, 1e-8, 1.0)).astype(np.float32)

    return {c: log_p[:, i] for c, i in code_to_col.items()}


def apply_country_prior_to_logits(
    sp_logits_f16: np.ndarray,
    codes: pd.Series,
    log_priors: dict[str, np.ndarray],
    venomous_mask_np: np.ndarray,
    beta: float,
    chunk_size: int = 2048,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n, k = sp_logits_f16.shape
    code_list = codes.fillna("UNKNOWN").astype(str).str.strip().str.upper().tolist()
    zero_vec = np.zeros(k, dtype=np.float32)

    p_agg = np.empty(n, dtype=np.float32)
    top1 = np.empty(n, dtype=np.int32)
    top5 = np.empty((n, 5), dtype=np.int32)

    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        chunk = sp_logits_f16[start:end].astype(np.float32)
        if beta > 0.0:
            prior_mat = np.stack(
                [log_priors.get(c, zero_vec) for c in code_list[start:end]], axis=0
            )
            chunk = chunk + beta * prior_mat

        chunk_max = chunk.max(axis=1, keepdims=True)
        exp_c = np.exp(chunk - chunk_max)
        probs = exp_c / exp_c.sum(axis=1, keepdims=True)

        p_agg[start:end] = (probs * venomous_mask_np[None, :]).sum(axis=1)
        part = np.argpartition(-chunk, kth=5, axis=1)[:, :5]
        row_idx = np.arange(end - start)[:, None]
        order = np.argsort(-chunk[row_idx, part], axis=1)
        sorted_top5 = part[row_idx, order]
        top5[start:end] = sorted_top5
        top1[start:end] = sorted_top5[:, 0]

    return p_agg, top1, top5


def compute_obs_level_eval(
    df: pd.DataFrame,
    probs: np.ndarray,
    sp_logits_f16: np.ndarray | None,
    codes: pd.Series | None,
    log_priors: dict[str, np.ndarray] | None,
    beta: float,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None
]:
    obs_ids = df["observation_id"].astype(str).to_numpy()
    y_bin_img = df["venomous"].to_numpy(dtype=np.int64)
    y_sp_img = df["species_idx"].to_numpy(dtype=np.int64)

    obs_groups: dict[str, list[int]] = {}
    for idx, oid in enumerate(obs_ids):
        obs_groups.setdefault(oid, []).append(idx)

    n_obs = len(obs_groups)
    y_bin_obs = np.empty(n_obs, dtype=np.int64)
    p_obs = np.empty(n_obs, dtype=np.float32)
    y_sp_obs = np.empty(n_obs, dtype=np.int64)
    top1_obs = np.empty(n_obs, dtype=np.int32) if sp_logits_f16 is not None else None
    top5_obs = (
        np.empty((n_obs, 5), dtype=np.int32) if sp_logits_f16 is not None else None
    )

    code_list = (
        codes.fillna("UNKNOWN").astype(str).str.strip().str.upper().tolist() if codes is not None else None
    )
    zero_vec = (
        np.zeros(sp_logits_f16.shape[1], dtype=np.float32)
        if sp_logits_f16 is not None
        else None
    )

    for i, idxs in enumerate(obs_groups.values()):
        y_bin_obs[i] = y_bin_img[idxs[0]]
        y_sp_obs[i] = y_sp_img[idxs[0]]
        p_obs[i] = float(np.mean(probs[idxs]))

        if sp_logits_f16 is not None:
            mean_logits = sp_logits_f16[idxs].astype(np.float32).mean(axis=0)
            if beta > 0.0 and log_priors is not None and code_list is not None:
                mean_logits = mean_logits + beta * log_priors.get(
                    code_list[idxs[0]], zero_vec
                )
            top5_idx = np.argpartition(-mean_logits, kth=5)[:5]
            top5_idx = top5_idx[np.argsort(-mean_logits[top5_idx])]
            top1_obs[i] = int(top5_idx[0])
            top5_obs[i] = top5_idx.astype(np.int32)

    return y_bin_obs, p_obs, y_sp_obs, top1_obs, top5_obs


# ======================= PUBLICATION-GRADE 300-DPI FIGURES (FIG 1-6) =======================


def _mode_display_label(model_name: str, level: str, compact: bool = False) -> str:
    if "VenoScan-Geo" in model_name:
        if level == "Observation":
            return (
                "Mode 4: VenoScan-Geo\n+ Multi-Angle (Full ER)"
                if compact
                else "Mode 4: VenoScan-Geo + Multi-Angle (Full ER)"
            )
        return (
            "Mode 3: VenoScan-Geo\n(Single-Photo + Country)"
            if compact
            else "Mode 3: VenoScan-Geo (Single-Photo + Country)"
        )
    if "VenoScan" in model_name:
        if level == "Observation":
            return (
                "Mode 2: VenoScan\n+ Multi-Angle (Visual)"
                if compact
                else "Mode 2: VenoScan + Multi-Angle (Visual)"
            )
        return (
            "Mode 1: VenoScan Base\n(Single-Photo, Visual)"
            if compact
            else "Mode 1: VenoScan Base (Single-Photo, Visual)"
        )
    return model_name


def plot_learning_curves(fig_dir: Path) -> None:
    single_head_specs = [
        ("exp1_custom_cnn", "Exp 1: Custom CNN (Scratch)", PALETTE["slate"]),
        ("exp2_resnet50", "Exp 2: ResNet-50 (Raw)", "#7F8C8D"),
        ("exp3_convnextv2_tiny_raw", "Exp 3: CNX2-Tiny (Raw)", PALETTE["amber"]),
        ("exp4_convnextv2_tiny_crop", "Exp 4: CNX2-Tiny (YOLO)", PALETTE["blue"]),
    ]
    dual_224_specs = [
        ("exp5_convnextv2_tiny_dual", "Exp 5: CNX2-Tiny (Dual 224)", PALETTE["purple"]),
        ("exp7_effnetv2_m_224", "Exp 7a: EffNetV2-M (224)", PALETTE["teal"]),
        ("exp6_convnextv2_base_224", "Exp 6a: CNX2-Base (224)", PALETTE["crimson"]),
    ]
    dual_384_specs = [
        ("exp6_convnextv2_base_384", "Exp 6b: CNX2-Base (384)", PALETTE["crimson"]),
        ("exp7_effnetv2_m_384", "Exp 7b: EffNetV2-M (384)", PALETTE["teal"]),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(18.4, 10.6))
    ax_l1, ax_l2, ax_pr, ax_roc, ax_cost, ax_sp = axes.ravel()

    # Panel A: Single-Head Binary BCE Loss (Exp 1-4)
    for exp_name, label, color in single_head_specs:
        hist_path = config.CHECKPOINTS_DIR / exp_name / "history.csv"
        if not hist_path.exists():
            continue
        hdf = pd.read_csv(hist_path)
        best_row = hdf.loc[hdf["val_pr_auc"].idxmax()]
        ax_l1.plot(
            hdf["epoch"],
            hdf["train_loss"],
            linestyle="--",
            linewidth=1.5,
            alpha=0.65,
            color=color,
        )
        ax_l1.plot(
            hdf["epoch"],
            hdf["val_loss"],
            marker="o",
            markersize=3.4,
            linewidth=2.1,
            color=color,
            label=f"{label} (Val {best_row['val_loss']:.3f})",
        )
        ax_l1.plot(
            best_row["epoch"],
            best_row["val_loss"],
            marker="*",
            markersize=9.0,
            color=color,
            markeredgecolor="#111111",
            markeredgewidth=0.5,
            zorder=6,
        )

    ax_l1.plot([], [], linestyle="-", linewidth=2.0, color="#333333", label="Solid = Val Loss (\u2605 best.pt)")
    ax_l1.plot([], [], linestyle="--", linewidth=1.6, color="#666666", label="Dashed = Train Loss")
    ax_l1.set_title("A. Single-Head Binary BCE Loss (Exp 1\u20134)")
    ax_l1.set_xlabel("Epoch")
    ax_l1.set_ylabel("Binary Cross-Entropy Loss (Native Scale)")
    ax_l1.set_ylim(0.08, 0.56)
    ax_l1.grid(True, linestyle=":", alpha=0.55)
    ax_l1.legend(fontsize=7.6, loc="lower left", ncol=1)

    # Panel B: Dual-Head ClinicalDualHeadLoss (Exp 5-7 + 384px 4-Epoch Polish)
    ax_l2.axvspan(16.5, 20.5, color="#ECFDF5", alpha=0.70, zorder=0)
    ax_l2.axvline(16.5, color="#047857", linestyle=":", linewidth=1.2, alpha=0.8)
    ax_l2.text(
        18.5,
        3.16,
        "384px Polish\n(4 Epochs)",
        ha="center",
        va="top",
        fontsize=7.8,
        fontweight="bold",
        color="#047857",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#047857", lw=0.8),
        zorder=5,
    )

    for exp_name, label, color in dual_224_specs:
        hist_path = config.CHECKPOINTS_DIR / exp_name / "history.csv"
        if not hist_path.exists():
            continue
        hdf = pd.read_csv(hist_path)
        best_row = hdf.loc[hdf["val_pr_auc"].idxmax()]
        lw = 2.4 if "base" in exp_name else 1.9
        ax_l2.plot(
            hdf["epoch"],
            hdf["train_loss"],
            linestyle="--",
            linewidth=1.5,
            alpha=0.62,
            color=color,
        )
        ax_l2.plot(
            hdf["epoch"],
            hdf["val_loss"],
            marker="o",
            markersize=3.4,
            linewidth=lw,
            color=color,
            label=f"{label} (Val {best_row['val_loss']:.2f})",
        )
        ax_l2.plot(
            best_row["epoch"],
            best_row["val_loss"],
            marker="*",
            markersize=9.0,
            color=color,
            markeredgecolor="#111111",
            markeredgewidth=0.5,
            zorder=6,
        )

    for exp384, lbl384, col384 in dual_384_specs:
        h384 = config.CHECKPOINTS_DIR / exp384 / "history.csv"
        if not h384.exists():
            continue
        d3 = pd.read_csv(h384)
        x384 = d3["epoch"] + 16.0
        best_row = d3.loc[d3["val_pr_auc"].idxmax()]
        ax_l2.plot(
            x384,
            d3["train_loss"],
            linestyle="--",
            linewidth=1.6,
            alpha=0.75,
            color=col384,
        )
        ax_l2.plot(
            x384,
            d3["val_loss"],
            marker="D",
            markersize=4.2,
            linewidth=2.3,
            color=col384,
            label=f"{lbl384} (Val {best_row['val_loss']:.2f})",
        )
        ax_l2.plot(
            best_row["epoch"] + 16.0,
            best_row["val_loss"],
            marker="*",
            markersize=9.5,
            color=col384,
            markeredgecolor="#111111",
            markeredgewidth=0.6,
            zorder=7,
        )

    ax_l2.plot([], [], linestyle="-", linewidth=2.0, color="#333333", label="Solid = Val | Dashed = Train")
    ax_l2.set_title("B. Dual-Head ClinicalDualHeadLoss (Exp 5\u20137)")
    ax_l2.set_xlabel("Stage-2 Epoch (1\u201316)  \u2192  Stage-3 384px Polish (P1\u2013P4)")
    ax_l2.set_ylabel("Multi-Task Clinical Loss (Native Scale)")
    ax_l2.set_xlim(0.5, 20.6)
    ax_l2.set_ylim(0.75, 3.28)
    ax_l2.set_xticks([2, 4, 6, 8, 10, 12, 14, 16, 17, 20])
    ax_l2.set_xticklabels(["2", "4", "6", "8", "10", "12", "14", "16", "P1", "P4"])
    ax_l2.grid(True, linestyle=":", alpha=0.55)
    ax_l2.legend(fontsize=7.3, loc="lower left", ncol=1)

    # Panels C-F: Validation PR-AUC, ROC-AUC, Cost/1k, and 1,784-Species Top-1
    stage2_targets = single_head_specs + dual_224_specs
    for exp_name, label, color in stage2_targets:
        hist_path = config.CHECKPOINTS_DIR / exp_name / "history.csv"
        if not hist_path.exists():
            continue
        hdf = pd.read_csv(hist_path)
        lw = 2.5 if "base" in exp_name else 1.85
        short_lbl = label.split(" (")[0] + (
            " (YOLO)" if "crop" in exp_name else (" (Dual)" if "tiny_dual" in exp_name else "")
        )
        ax_pr.plot(
            hdf["epoch"],
            hdf["val_pr_auc"],
            marker="o",
            markersize=3.3,
            linewidth=lw,
            color=color,
            label=short_lbl,
        )
        ax_roc.plot(
            hdf["epoch"],
            hdf["val_roc_auc"],
            marker="o",
            markersize=3.3,
            linewidth=lw,
            color=color,
            label=short_lbl,
        )
        ax_cost.plot(
            hdf["epoch"],
            hdf["val_cost_per_1k"],
            marker="o",
            markersize=3.3,
            linewidth=lw,
            color=color,
            label=short_lbl,
        )
        if "val_sp_top1" in hdf.columns and hdf["val_sp_top1"].max() > 0:
            ax_sp.plot(
                hdf["epoch"],
                hdf["val_sp_top1"] * 100.0,
                marker="s",
                markersize=3.8,
                linewidth=lw,
                color=color,
                label=label,
            )

    for exp384, lbl384, col384 in [
        ("exp6_convnextv2_base_384", "Exp 6b: Base 384px Peak", PALETTE["crimson"]),
        ("exp7_effnetv2_m_384", "Exp 7b: EffNetV2-M 384px Peak", PALETTE["teal"]),
    ]:
        h384 = config.CHECKPOINTS_DIR / exp384 / "history.csv"
        if h384.exists():
            d3 = pd.read_csv(h384)
            best_row = d3.loc[d3["val_pr_auc"].idxmax()]
            ax_pr.axhline(
                best_row["val_pr_auc"],
                color=col384,
                linestyle="--",
                linewidth=1.6,
                alpha=0.88,
                label=f"{lbl384} ({best_row['val_pr_auc']:.4f})",
            )
            ax_roc.axhline(
                best_row["val_roc_auc"],
                color=col384,
                linestyle="--",
                linewidth=1.6,
                alpha=0.88,
                label=f"{lbl384} ({best_row['val_roc_auc']:.4f})",
            )
            ax_cost.axhline(
                best_row["val_cost_per_1k"],
                color=col384,
                linestyle="--",
                linewidth=1.6,
                alpha=0.88,
                label=f"{lbl384} ({best_row['val_cost_per_1k']:.1f})",
            )
            ax_sp.axhline(
                best_row["val_sp_top1"] * 100.0,
                color=col384,
                linestyle="--",
                linewidth=1.6,
                alpha=0.88,
                label=f"{lbl384} ({best_row['val_sp_top1'] * 100.0:.1f}%)",
            )

    ax_pr.set_title("C. Validation PR-AUC Convergence")
    ax_pr.set_xlabel("Epoch")
    ax_pr.set_ylabel("PR-AUC (Average Precision)")
    ax_pr.grid(True, linestyle=":", alpha=0.55)
    ax_pr.legend(fontsize=7.3, loc="lower right")

    ax_roc.set_title("D. Validation ROC-AUC Convergence")
    ax_roc.set_xlabel("Epoch")
    ax_roc.set_ylabel("ROC-AUC")
    ax_roc.grid(True, linestyle=":", alpha=0.55)
    ax_roc.legend(fontsize=7.3, loc="lower right")

    ax_cost.set_title("E. Uncalibrated Validation Clinical Cost / 1k")
    ax_cost.set_xlabel("Epoch")
    ax_cost.set_ylabel("Cost (5\u00b7FN + 2\u00b7FP) per 1k [Lower is Better]")
    ax_cost.grid(True, linestyle=":", alpha=0.55)
    ax_cost.legend(fontsize=7.3, loc="upper right")

    ax_sp.set_title("F. Validation 1,784-Species Top-1 Accuracy (%)")
    ax_sp.set_xlabel("Epoch")
    ax_sp.set_ylabel("Top-1 Species Accuracy (%)")
    ax_sp.set_ylim(24, 63)
    ax_sp.grid(True, linestyle=":", alpha=0.55)
    ax_sp.legend(fontsize=7.6, loc="lower right")

    fig.suptitle(
        "VenoScan Pure-CNN Training Dynamics: Train/Val Loss & Metric Convergence Across All 9 Runs (Validation Split, n = 22,021)",
        fontsize=13.8,
        fontweight="bold",
        y=0.992,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    plt.savefig(fig_dir / "fig1_learning_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_roc_pr_curves(
    y_test_ref: np.ndarray,
    curves_list: list[tuple[str, np.ndarray, np.ndarray, float, str, str, float]],
    fig_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15.6, 8.0))
    ax_roc, ax_pr = axes

    axins = ax_roc.inset_axes([0.36, 0.09, 0.60, 0.56])

    legend_handles = []
    legend_labels = []

    for label, y_true, probs, tau_star, color, ls, lw in curves_list:
        fpr, tpr, _ = roc_curve(y_true, probs)
        roc_val = roc_auc_score(y_true, probs)
        (line,) = ax_roc.plot(fpr, tpr, linestyle=ls, linewidth=lw, color=color)
        axins.plot(fpr, tpr, linestyle=ls, linewidth=lw, color=color)

        prec, rec, _ = precision_recall_curve(y_true, probs)
        pr_val = average_precision_score(y_true, probs)
        ax_pr.plot(rec, prec, linestyle=ls, linewidth=lw, color=color)

        acc_val = accuracy_score(y_true, (probs >= tau_star).astype(int)) * 100.0
        legend_handles.append(line)
        legend_labels.append(
            f"{label}  [AUC={roc_val:.4f} | AP={pr_val:.4f} | Acc={acc_val:.1f}%]"
        )

    ax_roc.plot([0, 1], [0, 1], color="#AAAAAA", linestyle=":", linewidth=1.2)
    ax_roc.set_title("A. Receiver Operating Characteristic (Blind Test Set)", pad=10)
    ax_roc.set_xlabel("False Positive Rate (1 \u2212 Specificity)")
    ax_roc.set_ylabel("True Positive Rate (Venomous Recall)")
    ax_roc.set_xlim(-0.02, 1.02)
    ax_roc.set_ylim(-0.02, 1.03)
    ax_roc.grid(True, linestyle=":", alpha=0.55)

    axins.set_xlim(0.0, 0.16)
    axins.set_ylim(0.78, 1.005)
    axins.grid(True, linestyle=":", alpha=0.5)
    axins.set_title(
        "High-Recall Zoom (FPR 0.00\u20130.16)", fontsize=8.8, fontweight="bold", pad=5
    )
    axins.tick_params(labelsize=8.0)
    for spine in axins.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor("#555555")
        spine.set_linewidth(0.9)
    ax_roc.indicate_inset_zoom(axins, edgecolor="#888888", alpha=0.65)

    base_rate = float(y_test_ref.mean())
    ax_pr.axhline(base_rate, color="#999999", linestyle=":", linewidth=1.3)
    ax_pr.text(
        0.02,
        base_rate + 0.018,
        f"No-Skill Baseline (Image Prevalence = {base_rate:.3f})",
        fontsize=8.3,
        color="#666666",
        style="italic",
    )
    ax_pr.set_title(
        "B. Precision\u2013Recall Curve (Single-Photo & Multi-Angle Modes)", pad=10
    )
    ax_pr.set_xlabel("Venomous Recall (Sensitivity)")
    ax_pr.set_ylabel("Precision (Positive Predictive Value)")
    ax_pr.set_xlim(-0.02, 1.02)
    ax_pr.set_ylim(0.14, 1.03)
    ax_pr.grid(True, linestyle=":", alpha=0.55)

    fig.suptitle(
        "Discrimination Performance Across Ablation Stages & All 4 VenoScan Modes (Blind Test: n = 14,117 Images / 7,816 Sightings)",
        fontsize=13.4,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(left=0.06, right=0.98, top=0.90, bottom=0.29, wspace=0.18)

    fig.legend(
        legend_handles,
        legend_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.012),
        ncol=2,
        fontsize=8.2,
        frameon=True,
        facecolor="#FAFAFA",
        edgecolor="#CCCCCC",
        columnspacing=1.6,
        handlelength=2.3,
    )
    plt.savefig(fig_dir / "fig2_roc_pr_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_ablation_progression(summary_df: pd.DataFrame, fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16.2, 7.4), sharey=True)
    labels = [
        _mode_display_label(r.Model, r.Level, compact=False)
        for r in summary_df.itertuples()
    ]
    y_pos = np.arange(len(labels))

    def row_color(name: str) -> str:
        if "Exp 1" in name or "Exp 2" in name:
            return PALETTE["slate"]
        if "Tiny" in name:
            return PALETTE["blue"]
        if "Exp 6" in name or "Exp 7" in name:
            return PALETTE["teal"]
        if "Mode 4" in name:
            return "#B91C1C"
        if "Mode 3" in name:
            return "#EA580C"
        if "Mode 2" in name:
            return "#047857"
        return "#10B981"

    colors = [row_color(lbl) for lbl in labels]

    h = 0.38
    b1 = axes[0].barh(
        y_pos - h / 2,
        summary_df["PR-AUC"],
        height=h,
        color=colors,
        alpha=0.93,
        edgecolor="white",
        label="PR-AUC (Primary)",
    )
    axes[0].barh(
        y_pos + h / 2,
        summary_df["ROC-AUC"],
        height=h,
        color=colors,
        alpha=0.42,
        edgecolor="#333333",
        linewidth=0.6,
        label="ROC-AUC",
    )
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels, fontsize=8.9, fontweight="bold")
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 1.18)
    axes[0].set_xlabel("Score (Higher is Better)")
    axes[0].set_title("A. Discrimination Staircase (PR-AUC & ROC-AUC)")
    axes[0].grid(True, axis="x", linestyle=":", alpha=0.55)
    axes[0].legend(loc="upper right", fontsize=8.6)
    for bar, val in zip(b1, summary_df["PR-AUC"]):
        axes[0].text(
            val + 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}",
            va="center",
            fontsize=8.2,
            fontweight="bold",
        )

    b3 = axes[1].barh(
        y_pos,
        summary_df["Cost/1k"],
        height=0.62,
        color=colors,
        alpha=0.92,
        edgecolor="white",
    )
    axes[1].set_xlabel(
        "Clinical Cost per 1,000 Patients (5\u00b7FN + 2\u00b7FP) \u2014 Lower is Better"
    )
    axes[1].set_title("B. Calibrated Clinical Envenomation Triage Cost")
    axes[1].set_xlim(0, summary_df["Cost/1k"].max() * 1.24)
    axes[1].grid(True, axis="x", linestyle=":", alpha=0.55)
    for bar, val, rec in zip(b3, summary_df["Cost/1k"], summary_df["Recall%"]):
        axes[1].text(
            val + 10,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}  (Rec {rec:.1f}%)",
            va="center",
            fontsize=8.2,
            fontweight="bold",
        )

    fig.suptitle(
        "Controlled Ablation Study: From Scratch CNN to All 4 VenoScan Deployment Modes (Blind Test Split)",
        fontsize=13.6,
        fontweight="bold",
        y=1.005,
    )
    plt.tight_layout()
    plt.savefig(fig_dir / "fig3_ablation_progression.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_calibration_and_threshold(
    y_test: np.ndarray,
    raw_probs: np.ndarray,
    cal_vis_probs: np.ndarray,
    tau_vis: float,
    cal_geo_probs: np.ndarray,
    tau_geo: float,
    y_obs_geo: np.ndarray,
    p_obs_geo: np.ndarray,
    tau_obs_geo: float,
    fig_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 5.9))
    ax_rel, ax_thr = axes

    bins = np.linspace(0.0, 1.0, 16)
    for name, probs, color, style in [
        (
            f"Uncalibrated Visual Fusion (ECE = {compute_ece(y_test, raw_probs):.4f})",
            raw_probs,
            PALETTE["amber"],
            "o--",
        ),
        (
            f"Mode 1: VenoScan Base (ECE = {compute_ece(y_test, cal_vis_probs):.4f})",
            cal_vis_probs,
            PALETTE["blue"],
            "s-",
        ),
        (
            f"Mode 3: VenoScan-Geo (ECE = {compute_ece(y_test, cal_geo_probs):.4f})",
            cal_geo_probs,
            PALETTE["crimson"],
            "^-",
        ),
    ]:
        confs, accs = [], []
        for i in range(len(bins) - 1):
            lo, hi = bins[i], bins[i + 1]
            m = (probs >= lo) & (probs <= hi if i == len(bins) - 2 else probs < hi)
            if m.sum() >= 5:
                confs.append(probs[m].mean())
                accs.append(y_test[m].mean())
        ax_rel.plot(
            confs, accs, style, color=color, linewidth=2.2, markersize=5.8, label=name
        )

    ax_rel.plot(
        [0, 1],
        [0, 1],
        color="#666666",
        linestyle=":",
        linewidth=1.4,
        label="Perfect Calibration",
    )
    ax_rel.set_xlim(-0.02, 1.02)
    ax_rel.set_ylim(-0.02, 1.03)
    ax_rel.set_title("A. Dual-Head Platt Reliability Diagram (Blind Test, n = 14,117)")
    ax_rel.set_xlabel("Mean Predicted Venomous Probability")
    ax_rel.set_ylabel("Observed Venomous Frequency")
    ax_rel.grid(True, linestyle=":", alpha=0.55)
    ax_rel.legend(loc="upper left", fontsize=8.3)

    taus = np.linspace(0.05, 0.90, 171)

    def sweep_cost(yt: np.ndarray, pr: np.ndarray) -> np.ndarray:
        y1 = yt == 1
        y0 = ~y1
        n = len(yt)
        out = np.empty(len(taus), dtype=np.float64)
        for idx, t in enumerate(taus):
            p1 = pr >= t
            fn = int(np.sum(y1 & ~p1))
            fp = int(np.sum(y0 & p1))
            out[idx] = 1000.0 * (config.FN_COST * fn + config.FP_COST * fp) / n
        return out

    c_m1 = sweep_cost(y_test, cal_vis_probs)
    c_m3 = sweep_cost(y_test, cal_geo_probs)
    c_m4 = sweep_cost(y_obs_geo, p_obs_geo)

    ax_thr.plot(
        taus,
        c_m1,
        color=PALETTE["blue"],
        linewidth=2.3,
        label="Mode 1: VenoScan Base (175.7 at \u03c4*=0.255)",
    )
    ax_thr.plot(
        taus,
        c_m3,
        color="#EA580C",
        linewidth=2.4,
        label="Mode 3: VenoScan-Geo (126.5 at \u03c4*=0.280)",
    )
    ax_thr.plot(
        taus,
        c_m4,
        color=PALETTE["crimson"],
        linewidth=2.7,
        label="Mode 4: VenoScan-Geo + Multi-Angle (99.0 at \u03c4*=0.290)",
    )

    for tau_pt, y_arr, p_arr, col_pt in [
        (tau_vis, y_test, cal_vis_probs, PALETTE["blue"]),
        (tau_geo, y_test, cal_geo_probs, "#EA580C"),
        (tau_obs_geo, y_obs_geo, p_obs_geo, PALETTE["crimson"]),
    ]:
        pr_b = p_arr >= tau_pt
        fn_b = int(np.sum((y_arr == 1) & ~pr_b))
        fp_b = int(np.sum((y_arr == 0) & pr_b))
        c_pt = 1000.0 * (config.FN_COST * fn_b + config.FP_COST * fp_b) / len(y_arr)
        ax_thr.plot(
            tau_pt,
            c_pt,
            marker="o",
            markersize=6.8,
            color=col_pt,
            markeredgecolor="white",
            markeredgewidth=1.0,
            zorder=7,
        )

    ax_thr.axvspan(0.255, 0.290, color="#DBEAFE", alpha=0.55, zorder=0)
    ax_thr.axvline(
        2.0 / 7.0,
        color="#047857",
        linestyle="--",
        linewidth=2.0,
        label="Theoretical Bayes \u03c4_Bayes = 2/7 (0.286)",
    )
    ax_thr.axvline(
        tau_geo,
        color=PALETTE["navy"],
        linestyle=":",
        linewidth=1.7,
        label="Val-Frozen \u03c4* Band (0.255\u20130.290)",
    )
    ax_thr.axvline(
        0.50,
        color="#64748B",
        linestyle="-.",
        linewidth=1.5,
        label="Naive Default Cutoff (\u03c4 = 0.50)",
    )

    ax_thr.set_xlim(0.04, 0.91)
    ax_thr.set_ylim(75, 560)
    ax_thr.set_title("B. Asymmetric Clinical Cost Sweep (5\u00b7FN + 2\u00b7FP)")
    ax_thr.set_xlabel("Clinical Decision Threshold (\u03c4)")
    ax_thr.set_ylabel("Clinical Cost / 1,000 Encounters [Lower is Better]")
    ax_thr.grid(True, linestyle=":", alpha=0.55)
    ax_thr.legend(loc="upper right", fontsize=7.7, ncol=1)

    fig.suptitle(
        "Clinical Risk Calibration (5.67\u00d7 ECE Reduction) & Bayes-Optimal Operating Threshold Verification",
        fontsize=13.5,
        fontweight="bold",
        y=1.005,
    )
    plt.tight_layout()
    plt.savefig(
        fig_dir / "fig4_calibration_and_threshold.png", dpi=300, bbox_inches="tight"
    )
    plt.close(fig)


def plot_confusion_matrices(
    panels: list[tuple[str, np.ndarray, np.ndarray, float]], fig_dir: Path
) -> None:
    fig, axes = plt.subplots(
        2, 2, figsize=(12.6, 9.8), gridspec_kw={"wspace": 0.26, "hspace": 0.34}
    )

    for ax, (title, y_true, probs, tau) in zip(axes.flat, panels):
        preds = (probs >= tau).astype(int)
        cm = confusion_matrix(y_true, preds, labels=[0, 1])
        cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0
        fn, fp = cm[1, 0], cm[0, 1]
        acc = accuracy_score(y_true, preds) * 100.0
        cost_1k = 1000.0 * (config.FN_COST * fn + config.FP_COST * fp) / len(y_true)

        im = ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_edgecolor("#475569")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred\nHarmless", "Pred\nVenomous"], fontsize=9.6, fontweight="bold")
        ax.set_yticklabels(["True\nHarmless", "True\nVenomous"], fontsize=9.6, fontweight="bold")
        ax.set_title(
            f"{title}\n\u03c4*={tau:.3f} | n={len(y_true):,} | Acc={acc:.2f}% | Cost/1k={cost_1k:.2f}",
            fontsize=10.1,
            fontweight="bold",
            pad=8,
        )

        for r in range(2):
            for c in range(2):
                txt = f"{cm[r, c]:,}\n({cm_pct[r, c]:.1f}%)"
                color = "white" if cm_pct[r, c] > 55 else "#111111"
                ax.text(
                    c,
                    r,
                    txt,
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=12.0,
                    fontweight="bold",
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        "2\u00d72 Factorial Blind-Test Confusion Matrices Across All 4 VenoScan Deployment Modes\n"
        "(Reference Baseline Exp 2 ResNet-50: Acc 83.23% | Recall 65.82% [887 FN, 34.2% Missed] | Cost/1k = 523.98)",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
    )
    plt.savefig(fig_dir / "fig5_confusion_matrices.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_species_and_summary(summary_df: pd.DataFrame, fig_dir: Path) -> None:
    sp_df = summary_df[summary_df["SpTop1%"] != "-"].copy()
    if sp_df.empty:
        return
    sp_df["SpTop1%"] = sp_df["SpTop1%"].astype(float)
    sp_df["SpTop5%"] = sp_df["SpTop5%"].astype(float)

    fig, ax = plt.subplots(figsize=(15.0, 6.2))
    labels = []
    for r in sp_df.itertuples():
        if "VenoScan" in r.Model:
            labels.append(_mode_display_label(r.Model, r.Level, compact=True))
        else:
            short_m = (
                r.Model.replace("ConvNeXt-V2-", "CNX2-")
                .replace("EfficientNetV2-", "EffV2-")
                .replace(" (Dual-Head + GeM)", "\n(Dual+GeM)")
                .replace(" (224px)", "\n(224px)")
                .replace(" (384px + TTA)", "\n(384+TTA)")
            )
            labels.append(short_m)

    x = np.arange(len(labels))
    w = 0.37

    ax.axvspan(4.5, 8.5, color="#ECFDF5", alpha=0.65, zorder=0)
    b1 = ax.bar(
        x - w / 2,
        sp_df["SpTop1%"],
        width=w,
        color=PALETTE["navy"],
        alpha=0.94,
        label="1,784-Species Top-1 Accuracy (%)",
    )
    b2 = ax.bar(
        x + w / 2,
        sp_df["SpTop5%"],
        width=w,
        color=PALETTE["teal"],
        alpha=0.90,
        label="1,784-Species Top-5 Accuracy (%)",
    )

    ax.text(
        6.5,
        103.0,
        "4 VenoScan Modes: +17.9 pp Top-1 Lift (58.5% \u2192 76.4% Top-1; 92.7% Top-5)",
        ha="center",
        va="center",
        fontsize=9.1,
        fontweight="bold",
        color="#047857",
        bbox=dict(
            boxstyle="round,pad=0.25", facecolor="white", edgecolor="#047857", lw=0.95
        ),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5, fontweight="bold", rotation=12, ha="right")
    ax.set_ylim(0, 111)
    ax.set_ylabel("Fine-Grained Species Accuracy (%)")
    ax.set_title(
        "Auxiliary 1,784-Species Identification Progression: Single Backbones \u2192 Mode 1\u2013Mode 4 (Blind Test)"
    )
    ax.grid(True, axis="y", linestyle=":", alpha=0.55)
    ax.legend(loc="upper left", fontsize=9.3)

    for bar in b1:
        val = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 1.2,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.1,
            fontweight="bold",
            color=PALETTE["navy"],
        )
    for bar in b2:
        val = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 1.2,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.1,
            fontweight="bold",
            color=PALETTE["teal"],
        )

    plt.tight_layout()
    plt.savefig(
        fig_dir / "fig6_species_identification.png", dpi=300, bbox_inches="tight"
    )
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run GPU inference ignoring cached .npz predictions.",
    )
    args = parser.parse_args()

    cv2.setNumThreads(0)
    if config.DEVICE == "cuda":
        torch.backends.cudnn.benchmark = True
    t_start = time.time()

    preds_dir = config.RESULTS_DIR / "preds"
    fig_dir = config.RESULTS_DIR / "figures"
    preds_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    with open(config.SPECIES_MAP_JSON, "r", encoding="utf-8") as f:
        species_map = json.load(f)
    num_species = int(species_map["num_species"])
    ven_mask_np = np.array(species_map["venomous_mask"], dtype=np.float32)
    idx_to_binomial = {int(k): v for k, v in species_map["idx_to_binomial"].items()}

    train_df = pd.read_csv(config.TRAIN_CSV)
    val_df = pd.read_csv(config.VAL_CSV)
    test_df = pd.read_csv(config.TEST_CSV)
    box_lookup = load_box_lookup(config.BOXES_CSV)

    y_val = val_df["venomous"].to_numpy(dtype=np.int64)
    y_test = test_df["venomous"].to_numpy(dtype=np.int64)
    y_sp_test = test_df["species_idx"].to_numpy(dtype=np.int64)

    available_exps = [
        e for e in ALL_EXPS if (config.CHECKPOINTS_DIR / e / "best.pt").exists()
    ]
    print(
        f"Found {len(available_exps)}/{len(ALL_EXPS)} trained checkpoints (using cached .npz where valid)."
    )

    val_preds, test_preds = {}, {}
    for exp_name in available_exps:
        is_ens_member = exp_name in ENSEMBLE_EXPS
        val_preds[exp_name] = run_inference_split(
            exp_name,
            "val",
            val_df,
            box_lookup,
            num_species,
            ven_mask_np,
            preds_dir,
            use_tta=is_ens_member,
            save_full_sp_logits=is_ens_member,
            force=args.force,
        )
        test_preds[exp_name] = run_inference_split(
            exp_name,
            "test",
            test_df,
            box_lookup,
            num_species,
            ven_mask_np,
            preds_dir,
            use_tta=is_ens_member,
            save_full_sp_logits=is_ens_member,
            force=args.force,
        )

    calibration_params = {"models": {}}
    test_rows = []
    roc_pr_list = []
    saved_test_probs = {}

    curve_styles = {
        "exp1_custom_cnn": (PALETTE["slate"], ":", 1.6),
        "exp2_resnet50": ("#7F8C8D", "--", 1.7),
        "exp4_convnextv2_tiny_crop": (PALETTE["amber"], "--", 1.8),
        "exp5_convnextv2_tiny_dual": (PALETTE["purple"], "-.", 1.9),
        "exp7_effnetv2_m_384": (PALETTE["teal"], "-.", 1.9),
        "exp6_convnextv2_base_384": (PALETTE["blue"], "--", 2.0),
    }

    for exp_name in available_exps:
        vp, tp = val_preds[exp_name], test_preds[exp_name]
        is_dual = "p_agg" in vp

        if is_dual:
            cal = fit_dual_head_calibrator(vp["bin_logit"], vp["p_agg"], y_val)
            p_val_cal = apply_dual_head_calibrator(vp["bin_logit"], vp["p_agg"], cal)
            p_test_cal = apply_dual_head_calibrator(tp["bin_logit"], tp["p_agg"], cal)
        else:
            cal = fit_single_head_calibrator(vp["bin_logit"], y_val)
            p_val_cal = apply_single_head_calibrator(vp["bin_logit"], cal)
            p_test_cal = apply_single_head_calibrator(tp["bin_logit"], cal)

        tau_star, _ = find_optimal_clinical_threshold(y_val, p_val_cal)
        calibration_params["models"][exp_name] = {
            "dual_head": is_dual,
            "calibrator": cal,
            "tau_star": tau_star,
        }
        saved_test_probs[exp_name] = (p_test_cal, tau_star)

        m_test = compute_metrics(
            y_test,
            p_test_cal,
            tau_star,
            y_sp=y_sp_test if is_dual else None,
            sp_top1=tp.get("sp_top1"),
            sp_top5=tp.get("sp_top5"),
        )
        test_rows.append(
            {
                "Model": PRETTY_NAMES.get(exp_name, exp_name),
                "Level": "Image",
                "Acc%": m_test["acc"],
                "PR-AUC": m_test["pr_auc"],
                "ROC-AUC": m_test["roc_auc"],
                "Recall%": m_test["recall"],
                "Spec%": m_test["specificity"],
                "F1": m_test["f1"],
                "Cost/1k": m_test["cost_per_1k"],
                "ECE": m_test["ece"],
                "SpTop1%": m_test["sp_top1"] if m_test["sp_top1"] is not None else "-",
                "SpTop5%": m_test["sp_top5"] if m_test["sp_top5"] is not None else "-",
                "tau*": m_test["tau"],
            }
        )

    cm_panels = []

    if all(e in available_exps for e in ENSEMBLE_EXPS):
        e6, e7 = ENSEMBLE_EXPS
        v6, v7 = val_preds[e6], val_preds[e7]
        t6, t7 = test_preds[e6], test_preds[e7]

        best_w, best_w_pr = 0.70, -1.0
        for w in np.linspace(0.50, 0.90, 17):
            b_v = w * v6["bin_logit"] + (1.0 - w) * v7["bin_logit"]
            p_a = w * v6["p_agg"] + (1.0 - w) * v7["p_agg"]
            pr = average_precision_score(y_val, 0.5 * sigmoid_np(b_v) + 0.5 * p_a)
            if pr > best_w_pr:
                best_w_pr = pr
                best_w = float(round(w, 3))

        bin_val_ens = best_w * v6["bin_logit"] + (1.0 - best_w) * v7["bin_logit"]
        bin_test_ens = best_w * t6["bin_logit"] + (1.0 - best_w) * t7["bin_logit"]
        sp_val_ens = (
            best_w * v6["sp_logits"].astype(np.float32)
            + (1.0 - best_w) * v7["sp_logits"].astype(np.float32)
        ).astype(np.float16)
        sp_test_ens = (
            best_w * t6["sp_logits"].astype(np.float32)
            + (1.0 - best_w) * t7["sp_logits"].astype(np.float32)
        ).astype(np.float16)

        # VenoScan (Visual-Only, Image-Level)
        p_agg_val_vis, _, _ = apply_country_prior_to_logits(
            sp_val_ens, val_df["code"], {}, ven_mask_np, beta=0.0
        )
        p_agg_test_vis, top1_test_vis, top5_test_vis = apply_country_prior_to_logits(
            sp_test_ens, test_df["code"], {}, ven_mask_np, beta=0.0
        )

        cal_vis = fit_dual_head_calibrator(bin_val_ens, p_agg_val_vis, y_val)
        p_val_vis = apply_dual_head_calibrator(bin_val_ens, p_agg_val_vis, cal_vis)
        p_test_vis = apply_dual_head_calibrator(bin_test_ens, p_agg_test_vis, cal_vis)
        raw_test_vis = 0.5 * sigmoid_np(bin_test_ens) + 0.5 * p_agg_test_vis
        tau_vis, _ = find_optimal_clinical_threshold(y_val, p_val_vis)

        m_ens_vis_img = compute_metrics(
            y_test, p_test_vis, tau_vis, y_sp_test, top1_test_vis, top5_test_vis
        )
        test_rows.append(
            {
                "Model": NAME_VENOSCAN,
                "Level": "Image",
                "Acc%": m_ens_vis_img["acc"],
                "PR-AUC": m_ens_vis_img["pr_auc"],
                "ROC-AUC": m_ens_vis_img["roc_auc"],
                "Recall%": m_ens_vis_img["recall"],
                "Spec%": m_ens_vis_img["specificity"],
                "F1": m_ens_vis_img["f1"],
                "Cost/1k": m_ens_vis_img["cost_per_1k"],
                "ECE": m_ens_vis_img["ece"],
                "SpTop1%": m_ens_vis_img["sp_top1"],
                "SpTop5%": m_ens_vis_img["sp_top5"],
                "tau*": m_ens_vis_img["tau"],
            }
        )

        # VenoScan (Visual-Only, Observation-Level)
        y_vo, p_vo, _, _, _ = compute_obs_level_eval(
            val_df, p_val_vis, None, None, None, 0.0
        )
        tau_vis_obs, _ = find_optimal_clinical_threshold(y_vo, p_vo)
        y_to, p_to, y_sp_to, t1_to, t5_to = compute_obs_level_eval(
            test_df, p_test_vis, sp_test_ens, None, None, 0.0
        )
        m_ens_vis_obs = compute_metrics(y_to, p_to, tau_vis_obs, y_sp_to, t1_to, t5_to)
        test_rows.append(
            {
                "Model": NAME_VENOSCAN,
                "Level": "Observation",
                "Acc%": m_ens_vis_obs["acc"],
                "PR-AUC": m_ens_vis_obs["pr_auc"],
                "ROC-AUC": m_ens_vis_obs["roc_auc"],
                "Recall%": m_ens_vis_obs["recall"],
                "Spec%": m_ens_vis_obs["specificity"],
                "F1": m_ens_vis_obs["f1"],
                "Cost/1k": m_ens_vis_obs["cost_per_1k"],
                "ECE": m_ens_vis_obs["ece"],
                "SpTop1%": m_ens_vis_obs["sp_top1"],
                "SpTop5%": m_ens_vis_obs["sp_top5"],
                "tau*": m_ens_vis_obs["tau"],
            }
        )

        # VenoScan-Geo (Bayesian Country Prior — built strictly on train.csv, beta tuned on val.csv)
        country_log_priors = build_country_log_priors(
            train_df, num_species, smoothing=2.0
        )
        best_beta, best_beta_pr = 0.0, -1.0
        best_cal_geo, best_p_val_geo = None, None

        for beta in [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]:
            p_a_v, _, _ = apply_country_prior_to_logits(
                sp_val_ens, val_df["code"], country_log_priors, ven_mask_np, beta=beta
            )
            cal_g = fit_dual_head_calibrator(bin_val_ens, p_a_v, y_val)
            p_v_g = apply_dual_head_calibrator(bin_val_ens, p_a_v, cal_g)
            pr_g = average_precision_score(y_val, p_v_g)
            if pr_g > best_beta_pr:
                best_beta_pr = pr_g
                best_beta = float(beta)
                best_cal_geo = cal_g
                best_p_val_geo = p_v_g

        p_agg_test_geo, top1_test_geo, top5_test_geo = apply_country_prior_to_logits(
            sp_test_ens,
            test_df["code"],
            country_log_priors,
            ven_mask_np,
            beta=best_beta,
        )
        p_test_geo = apply_dual_head_calibrator(
            bin_test_ens, p_agg_test_geo, best_cal_geo
        )
        tau_geo, _ = find_optimal_clinical_threshold(y_val, best_p_val_geo)

        m_ens_geo_img = compute_metrics(
            y_test, p_test_geo, tau_geo, y_sp_test, top1_test_geo, top5_test_geo
        )
        test_rows.append(
            {
                "Model": NAME_VENOSCAN_GEO,
                "Level": "Image",
                "Acc%": m_ens_geo_img["acc"],
                "PR-AUC": m_ens_geo_img["pr_auc"],
                "ROC-AUC": m_ens_geo_img["roc_auc"],
                "Recall%": m_ens_geo_img["recall"],
                "Spec%": m_ens_geo_img["specificity"],
                "F1": m_ens_geo_img["f1"],
                "Cost/1k": m_ens_geo_img["cost_per_1k"],
                "ECE": m_ens_geo_img["ece"],
                "SpTop1%": m_ens_geo_img["sp_top1"],
                "SpTop5%": m_ens_geo_img["sp_top5"],
                "tau*": m_ens_geo_img["tau"],
            }
        )

        # VenoScan-Geo (Observation-Level)
        y_vo_g, p_vo_g, _, _, _ = compute_obs_level_eval(
            val_df, best_p_val_geo, None, None, None, 0.0
        )
        tau_geo_obs, _ = find_optimal_clinical_threshold(y_vo_g, p_vo_g)
        y_to_g, p_to_g, y_sp_to_g, t1_to_g, t5_to_g = compute_obs_level_eval(
            test_df,
            p_test_geo,
            sp_test_ens,
            test_df["code"],
            country_log_priors,
            best_beta,
        )
        m_ens_geo_obs = compute_metrics(
            y_to_g, p_to_g, tau_geo_obs, y_sp_to_g, t1_to_g, t5_to_g
        )
        test_rows.append(
            {
                "Model": NAME_VENOSCAN_GEO,
                "Level": "Observation",
                "Acc%": m_ens_geo_obs["acc"],
                "PR-AUC": m_ens_geo_obs["pr_auc"],
                "ROC-AUC": m_ens_geo_obs["roc_auc"],
                "Recall%": m_ens_geo_obs["recall"],
                "Spec%": m_ens_geo_obs["specificity"],
                "F1": m_ens_geo_obs["f1"],
                "Cost/1k": m_ens_geo_obs["cost_per_1k"],
                "ECE": m_ens_geo_obs["ece"],
                "SpTop1%": m_ens_geo_obs["sp_top1"],
                "SpTop5%": m_ens_geo_obs["sp_top5"],
                "tau*": m_ens_geo_obs["tau"],
            }
        )

        calibration_params["ensemble"] = {
            "members": list(ENSEMBLE_EXPS),
            "weight_convnext_base": best_w,
            "weight_effnetv2_m": round(1.0 - best_w, 3),
            "visual_only": {
                "calibrator": cal_vis,
                "tau_image": tau_vis,
                "tau_obs": tau_vis_obs,
            },
            "country_prior": {
                "smoothing": 2.0,
                "beta": best_beta,
                "calibrator": best_cal_geo,
                "tau_image": tau_geo,
                "tau_obs": tau_geo_obs,
            },
        }

        err_df = test_df[
            ["observation_id", "image_path", "binomial_name", "code", "venomous"]
        ].copy()
        err_df["prob_vis"] = np.round(p_test_vis, 5)
        err_df["prob_geo"] = np.round(p_test_geo, 5)
        err_df["pred_vis"] = (p_test_vis >= tau_vis).astype(int)
        err_df["pred_species_vis"] = [
            idx_to_binomial.get(int(i), "Unknown") for i in top1_test_vis
        ]
        err_df.to_csv(config.RESULTS_DIR / "test_predictions_ensemble.csv", index=False)

        # Build exact ordered ROC/PR curve list (Exp 1, 2, 4, 5, 7b, 6b, Mode 1, 2, 3, 4)
        for exp_key in [
            "exp1_custom_cnn",
            "exp2_resnet50",
            "exp4_convnextv2_tiny_crop",
            "exp5_convnextv2_tiny_dual",
            "exp7_effnetv2_m_384",
            "exp6_convnextv2_base_384",
        ]:
            if exp_key in saved_test_probs:
                p_c, t_c = saved_test_probs[exp_key]
                col_c, ls_c, lw_c = curve_styles[exp_key]
                roc_pr_list.append(
                    (PRETTY_NAMES[exp_key], y_test, p_c, t_c, col_c, ls_c, lw_c)
                )
        roc_pr_list.extend(
            [
                (
                    "Mode 1: VenoScan Base (Single-Photo)",
                    y_test,
                    p_test_vis,
                    tau_vis,
                    "#10B981",
                    "-",
                    2.3,
                ),
                (
                    "Mode 2: VenoScan + Multi-Angle",
                    y_to,
                    p_to,
                    tau_vis_obs,
                    "#047857",
                    "-",
                    2.6,
                ),
                (
                    "Mode 3: VenoScan-Geo (Single-Photo)",
                    y_test,
                    p_test_geo,
                    tau_geo,
                    "#EA580C",
                    "-",
                    2.4,
                ),
                (
                    "Mode 4: VenoScan-Geo + Multi-Angle",
                    y_to_g,
                    p_to_g,
                    tau_geo_obs,
                    "#B91C1C",
                    "-",
                    3.0,
                ),
            ]
        )

        cm_panels = [
            ("Mode 1: VenoScan Base (Single-Photo, Visual)", y_test, p_test_vis, tau_vis),
            (
                "Mode 3: VenoScan-Geo (Single-Photo + Country)",
                y_test,
                p_test_geo,
                tau_geo,
            ),
            ("Mode 2: VenoScan + Multi-Angle (Visual)", y_to, p_to, tau_vis_obs),
            ("Mode 4: VenoScan-Geo + Multi-Angle (Full ER)", y_to_g, p_to_g, tau_geo_obs),
        ]

        plot_calibration_and_threshold(
            y_test,
            raw_test_vis,
            p_test_vis,
            tau_vis,
            p_test_geo,
            tau_geo,
            y_to_g,
            p_to_g,
            tau_geo_obs,
            fig_dir,
        )

    with open(
        config.RESULTS_DIR / "calibration_params.json", "w", encoding="utf-8"
    ) as f:
        json.dump(calibration_params, f, indent=2)

    summary_df = pd.DataFrame(test_rows)
    summary_df.to_csv(config.RESULTS_DIR / "ablation_table_test.csv", index=False)
    (config.RESULTS_DIR / "ablation_table_test.md").write_text(
        df_to_markdown(summary_df), encoding="utf-8"
    )
    (config.RESULTS_DIR / "ablation_table_test.tex").write_text(
        df_to_latex(summary_df), encoding="utf-8"
    )

    plot_learning_curves(fig_dir)
    plot_roc_pr_curves(y_test, roc_pr_list, fig_dir)
    plot_ablation_progression(summary_df, fig_dir)
    if cm_panels:
        plot_confusion_matrices(cm_panels, fig_dir)
    plot_species_and_summary(summary_df, fig_dir)

    print(
        "\n================ FINAL BLIND TEST SET RESULTS (VENOSCAN / VENOSCAN-GEO) ================"
    )
    print(summary_df.to_string(index=False))
    if "ensemble" in calibration_params:
        ens = calibration_params["ensemble"]
        print(
            f"\nFrozen Val Calibration -> w_ConvNeXt={ens['weight_convnext_base']}, "
            f"w_EffNetV2M={ens['weight_effnetv2_m']}, geo_beta={ens['country_prior']['beta']}, "
            f"tau*_vis={ens['visual_only']['tau_image']} (obs {ens['visual_only']['tau_obs']}), "
            f"tau*_geo={ens['country_prior']['tau_image']} (obs {ens['country_prior']['tau_obs']})"
        )
    print(
        f"\nUpdated Figures 1–6 (300 DPI) + CSV/MD/LaTeX tables in: {config.RESULTS_DIR} ({time.time() - t_start:.1f}s)"
    )


if __name__ == "__main__":
    main()
