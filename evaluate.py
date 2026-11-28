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


# ======================= PUBLICATION-GRADE 300-DPI FIGURES (FIG 1–6) =======================


def plot_learning_curves(fig_dir: Path) -> None:
    targets = [
        ("exp1_custom_cnn", "Exp 1: Custom CNN", PALETTE["slate"]),
        ("exp2_resnet50", "Exp 2: ResNet-50", "#7F8C8D"),
        ("exp3_convnextv2_tiny_raw", "Exp 3: Tiny (Raw)", PALETTE["amber"]),
        ("exp4_convnextv2_tiny_crop", "Exp 4: Tiny (YOLO Crop)", PALETTE["blue"]),
        ("exp5_convnextv2_tiny_dual", "Exp 5: Tiny (Dual-Head)", PALETTE["purple"]),
        ("exp7_effnetv2_m_224", "Exp 7a: EffNetV2-M (224)", PALETTE["teal"]),
        (
            "exp6_convnextv2_base_224",
            "Exp 6a: ConvNeXt-V2-Base (224)",
            PALETTE["crimson"],
        ),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))
    ax_pr, ax_roc, ax_cost, ax_sp = axes.ravel()

    for exp_name, label, color in targets:
        hist_path = config.CHECKPOINTS_DIR / exp_name / "history.csv"
        if not hist_path.exists():
            continue
        hdf = pd.read_csv(hist_path)
        lw = 2.6 if "base" in exp_name else 1.9
        ax_pr.plot(
            hdf["epoch"],
            hdf["val_pr_auc"],
            marker="o",
            markersize=3.5,
            linewidth=lw,
            color=color,
            label=label,
        )
        ax_roc.plot(
            hdf["epoch"],
            hdf["val_roc_auc"],
            marker="o",
            markersize=3.5,
            linewidth=lw,
            color=color,
            label=label,
        )
        ax_cost.plot(
            hdf["epoch"],
            hdf["val_cost_per_1k"],
            marker="o",
            markersize=3.5,
            linewidth=lw,
            color=color,
            label=label,
        )
        if "val_sp_top1" in hdf.columns and hdf["val_sp_top1"].max() > 0:
            ax_sp.plot(
                hdf["epoch"],
                hdf["val_sp_top1"] * 100.0,
                marker="s",
                markersize=4,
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
                linewidth=1.4,
                alpha=0.85,
                label=f"{lbl384} ({best_row['val_pr_auc']:.4f})",
            )
            ax_roc.axhline(
                best_row["val_roc_auc"],
                color=col384,
                linestyle="--",
                linewidth=1.4,
                alpha=0.85,
            )
            ax_cost.axhline(
                best_row["val_cost_per_1k"],
                color=col384,
                linestyle="--",
                linewidth=1.4,
                alpha=0.85,
            )
            ax_sp.axhline(
                best_row["val_sp_top1"] * 100.0,
                color=col384,
                linestyle="--",
                linewidth=1.4,
                alpha=0.85,
                label=f"{lbl384} ({best_row['val_sp_top1']*100:.1f}%)",
            )

    ax_pr.set_title("A. Validation PR-AUC Convergence")
    ax_pr.set_xlabel("Epoch")
    ax_pr.set_ylabel("PR-AUC (Average Precision)")
    ax_pr.grid(True, linestyle=":", alpha=0.55)
    ax_pr.legend(fontsize=8, loc="lower right")

    ax_roc.set_title("B. Validation ROC-AUC Convergence")
    ax_roc.set_xlabel("Epoch")
    ax_roc.set_ylabel("ROC-AUC")
    ax_roc.grid(True, linestyle=":", alpha=0.55)

    ax_cost.set_title("C. Uncalibrated Clinical Cost / 1,000 Patients")
    ax_cost.set_xlabel("Epoch")
    ax_cost.set_ylabel("Cost (5·FN + 2·FP) per 1k [Lower is Better]")
    ax_cost.grid(True, linestyle=":", alpha=0.55)

    ax_sp.set_title("D. 1,784-Species Top-1 Accuracy (Dual-Head Models)")
    ax_sp.set_xlabel("Epoch")
    ax_sp.set_ylabel("Top-1 Species Accuracy (%)")
    ax_sp.grid(True, linestyle=":", alpha=0.55)
    ax_sp.legend(fontsize=8, loc="lower right")

    fig.suptitle(
        "VenoScan Backbone Training Dynamics Across All Pure-CNN Experiments (Validation Split, n = 22,021)",
        fontsize=13.5,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(fig_dir / "fig1_learning_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_roc_pr_curves(
    y_test: np.ndarray,
    curves_list: list[tuple[str, np.ndarray, str, str]],
    fig_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 7.2))
    ax_roc, ax_pr = axes

    # Spacious High-Recall Zoom inset in open lower-right area (zero legend overlap)
    axins = ax_roc.inset_axes([0.36, 0.09, 0.60, 0.56])

    legend_handles = []
    legend_labels = []

    for label, probs, color, ls in curves_list:
        fpr, tpr, _ = roc_curve(y_test, probs)
        roc_val = roc_auc_score(y_test, probs)
        lw = 2.6 if "VenoScan" in label else 1.8
        (line,) = ax_roc.plot(fpr, tpr, linestyle=ls, linewidth=lw, color=color)
        axins.plot(fpr, tpr, linestyle=ls, linewidth=lw, color=color)

        prec, rec, _ = precision_recall_curve(y_test, probs)
        pr_val = average_precision_score(y_test, probs)
        ax_pr.plot(rec, prec, linestyle=ls, linewidth=lw, color=color)

        legend_handles.append(line)
        legend_labels.append(f"{label}  [AUC = {roc_val:.4f} | AP = {pr_val:.4f}]")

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
    axins.set_title("High-Recall Zoom (FPR 0.00\u20130.16)", fontsize=8.8, fontweight="bold", pad=5)
    axins.tick_params(labelsize=8.0)
    for spine in axins.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor("#555555")
        spine.set_linewidth(0.9)
    ax_roc.indicate_inset_zoom(axins, edgecolor="#888888", alpha=0.65)

    base_rate = float(y_test.mean())
    ax_pr.axhline(base_rate, color="#999999", linestyle=":", linewidth=1.3)
    ax_pr.text(
        0.02,
        base_rate + 0.018,
        f"No-Skill Baseline (Prevalence = {base_rate:.3f})",
        fontsize=8.3,
        color="#666666",
        style="italic",
    )
    ax_pr.set_title("B. Precision\u2013Recall Curve (Blind Test Set, 18.4% Venomous)", pad=10)
    ax_pr.set_xlabel("Venomous Recall (Sensitivity)")
    ax_pr.set_ylabel("Precision (Positive Predictive Value)")
    ax_pr.set_xlim(-0.02, 1.02)
    ax_pr.set_ylim(0.14, 1.03)
    ax_pr.grid(True, linestyle=":", alpha=0.55)

    fig.suptitle(
        "Discrimination Performance Across Ablation Stages & VenoScan (Official Blind Test Split, n = 14,117)",
        fontsize=13.8,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(left=0.06, right=0.98, top=0.90, bottom=0.25, wspace=0.18)

    fig.legend(
        legend_handles,
        legend_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=2,
        fontsize=8.6,
        frameon=True,
        facecolor="#FAFAFA",
        edgecolor="#CCCCCC",
        columnspacing=1.8,
        handlelength=2.4,
    )
    plt.savefig(fig_dir / "fig2_roc_pr_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)



def plot_ablation_progression(summary_df: pd.DataFrame, fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.6), sharey=True)
    labels = [
        f"{r.Model} [{r.Level}]" if "VenoScan" in r.Model else r.Model
        for r in summary_df.itertuples()
    ]
    y_pos = np.arange(len(labels))

    def row_color(name: str) -> str:
        if "Exp 1" in name or "Exp 2" in name:
            return PALETTE["slate"]
        if "Tiny" in name:
            return PALETTE["blue"]
        if "Base" in name or "EfficientNet" in name:
            return PALETTE["teal"]
        if "VenoScan-Geo" in name:
            return PALETTE["crimson"]
        return PALETTE["green"]

    colors = [row_color(lbl) for lbl in labels]

    h = 0.38
    b1 = axes[0].barh(
        y_pos - h / 2,
        summary_df["PR-AUC"],
        height=h,
        color=colors,
        alpha=0.92,
        edgecolor="white",
        label="PR-AUC (Primary)",
    )
    axes[0].barh(
        y_pos + h / 2,
        summary_df["ROC-AUC"],
        height=h,
        color=colors,
        alpha=0.45,
        edgecolor="#333333",
        linewidth=0.6,
        label="ROC-AUC",
    )
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels, fontsize=8.8)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 1.18)
    axes[0].set_xlabel("Score (Higher is Better)")
    axes[0].set_title("A. Discrimination Staircase (PR-AUC & ROC-AUC)")
    axes[0].grid(True, axis="x", linestyle=":", alpha=0.55)
    axes[0].legend(loc="upper right", fontsize=8.5)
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
        "Clinical Cost per 1,000 Patients (5·FN + 2·FP) — Lower is Better"
    )
    axes[1].set_title("B. Calibrated Clinical Envenomation Triage Cost")
    axes[1].set_xlim(0, summary_df["Cost/1k"].max() * 1.20)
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
        "Controlled Ablation Study: From Scratch CNN to VenoScan & VenoScan-Geo (Blind Test Split)",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    plt.savefig(fig_dir / "fig3_ablation_progression.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_calibration_and_threshold(
    y_test: np.ndarray,
    raw_probs: np.ndarray,
    cal_probs: np.ndarray,
    tau_star: float,
    fig_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.6))
    ax_rel, ax_thr = axes

    bins = np.linspace(0.0, 1.0, 16)
    for name, probs, color, style in [
        (
            f"Uncalibrated Fusion (ECE = {compute_ece(y_test, raw_probs):.4f})",
            raw_probs,
            PALETTE["amber"],
            "o--",
        ),
        (
            f"Calibrated VenoScan (ECE = {compute_ece(y_test, cal_probs):.4f})",
            cal_probs,
            PALETTE["blue"],
            "s-",
        ),
    ]:
        confs, accs = [], []
        for i in range(len(bins) - 1):
            lo, hi = bins[i], bins[i + 1]
            m = (probs >= lo) & (probs <= hi if i == len(bins) - 2 else probs < hi)
            if m.sum() >= 15:
                confs.append(probs[m].mean())
                accs.append(y_test[m].mean())
        ax_rel.plot(
            confs, accs, style, color=color, linewidth=2.2, markersize=6, label=name
        )

    ax_rel.plot(
        [0, 1],
        [0, 1],
        color="#666666",
        linestyle=":",
        linewidth=1.4,
        label="Perfect Calibration",
    )
    ax_rel.set_title("A. Probability Calibration Reliability Diagram (Test)")
    ax_rel.set_xlabel("Mean Predicted Venomous Probability")
    ax_rel.set_ylabel("Observed Venomous Frequency")
    ax_rel.grid(True, linestyle=":", alpha=0.55)
    ax_rel.legend(loc="upper left", fontsize=8.5)

    taus = np.linspace(0.05, 0.90, 86)
    costs, recalls, specs = [], [], []
    for t in taus:
        preds = (cal_probs >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, preds, labels=[0, 1]).ravel()
        costs.append(1000.0 * (config.FN_COST * fn + config.FP_COST * fp) / len(y_test))
        recalls.append(100.0 * tp / max(1, tp + fn))
        specs.append(100.0 * tn / max(1, tn + fp))

    ax_thr.plot(
        taus,
        costs,
        color=PALETTE["crimson"],
        linewidth=2.5,
        label="Clinical Cost / 1k (5·FN + 2·FP)",
    )
    ax_thr.axvline(
        tau_star,
        color=PALETTE["navy"],
        linestyle="--",
        linewidth=1.8,
        label=f"Val-Frozen $\\tau^*$ = {tau_star:.3f}",
    )
    ax_thr.axvline(
        0.50,
        color="#888888",
        linestyle=":",
        linewidth=1.4,
        label="Default Cutoff ($\\tau$ = 0.50)",
    )
    ax_thr.set_title("B. Clinical Decision Threshold Analysis (Test Set)")
    ax_thr.set_xlabel("Decision Threshold ($\\tau$)")
    ax_thr.set_ylabel(
        "Clinical Cost / 1,000 Patients [Lower is Better]", color=PALETTE["crimson"]
    )
    ax_thr.tick_params(axis="y", labelcolor=PALETTE["crimson"])
    ax_thr.grid(True, linestyle=":", alpha=0.55)

    ax_r = ax_thr.twinx()
    ax_r.spines["right"].set_visible(True)
    ax_r.plot(
        taus,
        recalls,
        color=PALETTE["teal"],
        linewidth=2.0,
        linestyle="-.",
        label="Venomous Recall (%)",
    )
    ax_r.plot(
        taus,
        specs,
        color=PALETTE["slate"],
        linewidth=1.6,
        linestyle="--",
        alpha=0.75,
        label="Harmless Specificity (%)",
    )
    ax_r.set_ylabel("Sensitivity / Specificity (%)", color=PALETTE["teal"])
    ax_r.set_ylim(50, 102)
    ax_r.tick_params(axis="y", labelcolor=PALETTE["teal"])

    lines1, labels1 = ax_thr.get_legend_handles_labels()
    lines2, labels2 = ax_r.get_legend_handles_labels()
    ax_thr.legend(
        lines1 + lines2, labels1 + labels2, loc="upper center", fontsize=7.8, ncol=2
    )

    fig.suptitle(
        "Clinical Risk Calibration & Asymmetric Cost Operating Point (VenoScan 80/20 Visual Ensemble)",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    plt.savefig(
        fig_dir / "fig4_calibration_and_threshold.png", dpi=300, bbox_inches="tight"
    )
    plt.close(fig)


def plot_confusion_matrices(
    panels: list[tuple[str, np.ndarray, np.ndarray, float]], fig_dir: Path
) -> None:
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.8))
    if len(panels) == 1:
        axes = [axes]

    for ax, (title, y_true, probs, tau) in zip(axes, panels):
        preds = (probs >= tau).astype(int)
        cm = confusion_matrix(y_true, preds, labels=[0, 1])
        cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0
        fn, fp = cm[1, 0], cm[0, 1]
        cost_1k = 1000.0 * (config.FN_COST * fn + config.FP_COST * fp) / len(y_true)

        im = ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
        for s in ax.spines.values():
            s.set_visible(True)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred\nHarmless", "Pred\nVenomous"], fontsize=9.5)
        ax.set_yticklabels(["True\nHarmless", "True\nVenomous"], fontsize=9.5)
        ax.set_title(
            f"{title}\n$\\tau^*$={tau:.3f} | Cost/1k={cost_1k:.1f}", fontsize=10.5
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
                    fontsize=11,
                    fontweight="bold",
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        "Test Set Confusion Matrices: Baseline vs. VenoScan vs. VenoScan-Geo (Observation Level)",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(fig_dir / "fig5_confusion_matrices.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_species_and_summary(summary_df: pd.DataFrame, fig_dir: Path) -> None:
    sp_df = summary_df[summary_df["SpTop1%"] != "-"].copy()
    if sp_df.empty:
        return
    sp_df["SpTop1%"] = sp_df["SpTop1%"].astype(float)
    sp_df["SpTop5%"] = sp_df["SpTop5%"].astype(float)

    fig, ax = plt.subplots(figsize=(13.0, 5.5))
    labels = [
        f"{r.Model.replace('Exp ', '').replace('ConvNeXt-V2-', 'CNX2-').replace('EfficientNetV2-', 'EffV2-').replace(' (80/20 Visual Ensemble)', '').replace(' (Ensemble + Country)', '')}\n({r.Level})"
        for r in sp_df.itertuples()
    ]
    x = np.arange(len(labels))
    w = 0.36

    b1 = ax.bar(
        x - w / 2,
        sp_df["SpTop1%"],
        width=w,
        color=PALETTE["navy"],
        label="1,784-Species Top-1 Accuracy (%)",
    )
    b2 = ax.bar(
        x + w / 2,
        sp_df["SpTop5%"],
        width=w,
        color=PALETTE["teal"],
        alpha=0.88,
        label="1,784-Species Top-5 Accuracy (%)",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.4, rotation=15, ha="right")
    ax.set_ylim(0, 108)
    ax.set_ylabel("Fine-Grained Species Accuracy (%)")
    ax.set_title(
        "Auxiliary 1,784-Species Identification Progression on Blind Test Set (Single Backbones → VenoScan → VenoScan-Geo)"
    )
    ax.grid(True, axis="y", linestyle=":", alpha=0.55)
    ax.legend(loc="upper left", fontsize=9.5)

    for bar in b1:
        val = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 1.2,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )
    for bar in b2:
        val = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 1.2,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8,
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
        "exp1_custom_cnn": (PALETTE["slate"], ":"),
        "exp2_resnet50": ("#7F8C8D", "--"),
        "exp4_convnextv2_tiny_crop": (PALETTE["amber"], "--"),
        "exp5_convnextv2_tiny_dual": (PALETTE["purple"], "-."),
        "exp7_effnetv2_m_384": (PALETTE["teal"], "-."),
        "exp6_convnextv2_base_384": (PALETTE["blue"], "-"),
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

        if exp_name in curve_styles:
            col, ls = curve_styles[exp_name]
            roc_pr_list.append((PRETTY_NAMES[exp_name], p_test_cal, col, ls))

    cm_panels = []
    if "exp2_resnet50" in saved_test_probs:
        p_r50, t_r50 = saved_test_probs["exp2_resnet50"]
        cm_panels.append(("Exp 2: ResNet-50 (Baseline)", y_test, p_r50, t_r50))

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
        roc_pr_list.append((NAME_VENOSCAN, p_test_vis, PALETTE["green"], "-"))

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
        cm_panels.append(("VenoScan (Visual, Test Obs)", y_to, p_to, tau_vis_obs))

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
        roc_pr_list.append((NAME_VENOSCAN_GEO, p_test_geo, PALETTE["crimson"], "-"))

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
        cm_panels.append(
            ("VenoScan-Geo (ER Mode, Test Obs)", y_to_g, p_to_g, tau_geo_obs)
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

        plot_calibration_and_threshold(
            y_test, raw_test_vis, p_test_vis, tau_vis, fig_dir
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
