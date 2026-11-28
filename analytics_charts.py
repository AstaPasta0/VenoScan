import config  # Initializes portable paths & local .cache/ first

import os

os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

import config
from evaluate import (
    ALL_EXPS,
    ENSEMBLE_EXPS,
    PRETTY_NAMES,
    apply_country_prior_to_logits,
    apply_dual_head_calibrator,
    apply_single_head_calibrator,
    build_country_log_priors,
    compute_ece,
    compute_obs_level_eval,
)

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#CCCCCC",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)

PALETTE = {
    "navy": "#1B365D",
    "blue": "#1F77B4",
    "teal": "#008080",
    "green": "#1B9E77",
    "amber": "#E69F00",
    "crimson": "#C0392B",
    "slate": "#5C6B73",
    "purple": "#7B4F9D",
}


def plot_dataset_eda(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, fig_dir: Path
) -> None:
    boxes_df = pd.read_csv(config.BOXES_CSV)
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.0))
    ax1, ax2, ax3, ax4 = axes.ravel()

    # A. Split Class Imbalance (Harmless vs Venomous)
    splits = ["Train\n(132,124)", "Validation\n(22,021)", "Blind Test\n(14,117)"]
    dfs = [train_df, val_df, test_df]
    harm_counts = [int((d["venomous"] == 0).sum()) for d in dfs]
    ven_counts = [int((d["venomous"] == 1).sum()) for d in dfs]
    x = np.arange(len(splits))
    w = 0.36

    b_h = ax1.bar(
        x - w / 2, harm_counts, width=w, color=PALETTE["teal"], label="Harmless (0)"
    )
    b_v = ax1.bar(
        x + w / 2, ven_counts, width=w, color=PALETTE["crimson"], label="Venomous (1)"
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(splits)
    ax1.set_ylabel("Number of Images")
    ax1.set_title("A. Dataset Split & Class Imbalance (81.1% vs. 18.9%)")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.55)
    ax1.legend()
    for bar, d in zip(b_h, dfs):
        pct = 100.0 * bar.get_height() / len(d)
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1800,
            f"{bar.get_height():,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    for bar, d in zip(b_v, dfs):
        pct = 100.0 * bar.get_height() / len(d)
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1800,
            f"{bar.get_height():,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
            color=PALETTE["crimson"],
        )
    ax1.set_ylim(0, max(harm_counts) * 1.18)

    # B. Long-Tail Species Frequency Histogram
    sp_counts = train_df["species_idx"].value_counts().values
    bins = np.logspace(0, np.log10(sp_counts.max() + 1), 32)
    ax2.hist(sp_counts, bins=bins, color=PALETTE["navy"], edgecolor="white", alpha=0.88)
    ax2.set_xscale("log")
    med = float(np.median(sp_counts))
    mean = float(np.mean(sp_counts))
    ax2.axvline(
        med,
        color=PALETTE["amber"],
        linestyle="--",
        linewidth=2,
        label=f"Median = {med:.0f} imgs/species",
    )
    ax2.axvline(
        mean,
        color=PALETTE["crimson"],
        linestyle="-.",
        linewidth=2,
        label=f"Mean = {mean:.1f} imgs/species",
    )
    ax2.set_xlabel("Training Images per Species (Log Scale, K = 1,784 Species)")
    ax2.set_ylabel("Number of Species")
    ax2.set_title(
        "B. Long-Tail Species Distribution (Justifying Inverse-Sqrt Sampling)"
    )
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(fontsize=8.5)

    # C. Images per Observation Histogram
    all_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    obs_sizes = all_df.groupby("observation_id").size().clip(upper=6)
    counts_by_k = obs_sizes.value_counts().sort_index()
    labels_k = [str(k) if k < 6 else "6+" for k in counts_by_k.index]
    bars_k = ax3.bar(
        labels_k,
        counts_by_k.values,
        color=PALETTE["blue"],
        edgecolor="white",
        alpha=0.9,
    )
    ax3.set_xlabel("Photos per Snake Sighting (observation_id)")
    ax3.set_ylabel("Number of Unique Sightings")
    ax3.set_title("C. Multi-Photo Observation Density (Avg 1.80 Photos / Sighting)")
    ax3.grid(True, axis="y", linestyle=":", alpha=0.55)
    total_obs = len(obs_sizes)
    for bar in bars_k:
        h = bar.get_height()
        ax3.text(
            bar.get_x() + bar.get_width() / 2,
            h + 700,
            f"{100.0 * h / total_obs:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax3.set_ylim(0, counts_by_k.max() * 1.15)

    # D. YOLO Bounding-Box Background Removal Histogram
    active = boxes_df[boxes_df["conf"] >= config.YOLO_USE_CONF]
    bg_removed_pct = (1.0 - active["area_ratio"].clip(0.0, 1.0)) * 100.0
    ax4.hist(
        bg_removed_pct, bins=30, color=PALETTE["green"], edgecolor="white", alpha=0.88
    )
    mean_bg = float(bg_removed_pct.mean())
    ax4.axvline(
        mean_bg,
        color=PALETTE["crimson"],
        linestyle="--",
        linewidth=2,
        label=f"Mean Background Cut = {mean_bg:.1f}%",
    )
    ax4.set_xlabel("Background Clutter Removed by YOLOv8m-oiv7 Box (%)")
    ax4.set_ylabel("Number of Detected Images")
    ax4.set_title(
        f"D. Localization Impact ({len(active):,} Detected / {100.0 * len(active) / len(boxes_df):.1f}% at conf ≥ {config.YOLO_USE_CONF})"
    )
    ax4.grid(True, linestyle=":", alpha=0.55)
    ax4.legend(fontsize=8.5)

    fig.suptitle(
        "SnakeCLEF 2023 Dataset & Localization Exploratory Analysis (168,262 Verified RGB Images)",
        fontsize=13.5,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(
        fig_dir / "fig7_dataset_eda_histograms.png", dpi=300, bbox_inches="tight"
    )
    plt.close(fig)


def plot_probability_histograms(
    panels: list[tuple[str, np.ndarray, np.ndarray, float]], fig_dir: Path
) -> None:
    fig, axes = plt.subplots(
        1, len(panels), figsize=(4.6 * len(panels), 4.7), sharey=False
    )
    if len(panels) == 1:
        axes = [axes]

    bins = np.linspace(0.0, 1.0, 41)
    for ax, (title, y_true, probs, tau) in zip(axes, panels):
        p_harm = probs[y_true == 0]
        p_ven = probs[y_true == 1]
        ax.hist(
            p_harm,
            bins=bins,
            density=True,
            alpha=0.62,
            color=PALETTE["teal"],
            edgecolor="white",
            label=f"True Harmless ({len(p_harm):,})",
        )
        ax.hist(
            p_ven,
            bins=bins,
            density=True,
            alpha=0.62,
            color=PALETTE["crimson"],
            edgecolor="white",
            label=f"True Venomous ({len(p_ven):,})",
        )
        ax.axvline(
            tau,
            color=PALETTE["navy"],
            linestyle="--",
            linewidth=2.0,
            label=f"Clinical $\\tau^*$ = {tau:.3f}",
        )
        ax.set_yscale("log")
        ax.set_xlabel("Calibrated Risk $P(\\mathrm{Venomous})$")
        ax.set_ylabel("Density (Log Scale)")
        ax.set_title(title, fontsize=10.2)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(fontsize=7.6, loc="upper center")

    fig.suptitle(
        "Predicted Risk-Score Separation Histograms on Blind Test Set (Baseline vs. Backbones vs. VenoScan)",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(
        fig_dir / "fig8_probability_histograms.png", dpi=300, bbox_inches="tight"
    )
    plt.close(fig)


def plot_metrics_dashboard(report_df: pd.DataFrame, fig_dir: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(15.0, 10.6))
    ax1, ax2 = axes

    labels = [
        r.Model.replace("Exp ", "")
        .replace("ConvNeXt-V2-", "CNX2-")
        .replace("EfficientNetV2-", "EffV2-")
        + (f"\n[{r.Level}]" if "VenoScan" in r.Model else "")
        for r in report_df.itertuples()
    ]
    x = np.arange(len(labels))
    w = 0.19

    b1 = ax1.bar(
        x - 1.5 * w,
        report_df["Acc%"],
        width=w,
        color=PALETTE["navy"],
        label="Accuracy (%)",
    )
    b2 = ax1.bar(
        x - 0.5 * w,
        report_df["Precision%"],
        width=w,
        color=PALETTE["amber"],
        label="Precision (%)",
    )
    b3 = ax1.bar(
        x + 0.5 * w,
        report_df["Recall%"],
        width=w,
        color=PALETTE["crimson"],
        label="Venomous Recall (%)",
    )
    b4 = ax1.bar(
        x + 1.5 * w,
        report_df["Spec%"],
        width=w,
        color=PALETTE["teal"],
        label="Specificity (%)",
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8, rotation=18, ha="right")
    ax1.set_ylim(25, 109)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title(
        "A. Complete Classification Metrics Across All Models & VenoScan Modes (Blind Test Set)"
    )
    ax1.grid(True, axis="y", linestyle=":", alpha=0.55)
    ax1.legend(loc="lower right", ncol=4, fontsize=9)

    for bar in b3:
        val = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.8,
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.2,
            fontweight="bold",
            color=PALETTE["crimson"],
        )

    ax2.plot(
        x,
        report_df["ROC-AUC"],
        marker="o",
        linewidth=2.4,
        markersize=6,
        color=PALETTE["navy"],
        label="ROC-AUC",
    )
    ax2.plot(
        x,
        report_df["PR-AUC"],
        marker="s",
        linewidth=2.4,
        markersize=6,
        color=PALETTE["green"],
        label="PR-AUC (Primary)",
    )
    ax2.plot(
        x,
        report_df["F1"],
        marker="^",
        linewidth=2.4,
        markersize=6.5,
        color=PALETTE["crimson"],
        label="Venomous F1-Score",
    )

    for xi, (f1v, prv) in enumerate(zip(report_df["F1"], report_df["PR-AUC"])):
        ax2.annotate(
            f"{f1v:.3f}",
            (xi, f1v),
            textcoords="offset points",
            xytext=(0, -14),
            ha="center",
            fontsize=7.8,
            fontweight="bold",
            color=PALETTE["crimson"],
        )
        ax2.annotate(
            f"{prv:.3f}",
            (xi, prv),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            fontsize=7.8,
            color=PALETTE["green"],
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8, rotation=18, ha="right")
    ax2.set_ylim(0.28, 1.09)
    ax2.set_ylabel("Score (0.0 – 1.0)")
    ax2.set_title(
        "B. F1-Score, PR-AUC, and ROC-AUC Trajectory Across the Ablation Ladder"
    )
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(loc="lower right", fontsize=9.5)

    fig.suptitle(
        "Comprehensive Performance Dashboard: Accuracy, Precision, Recall, Specificity, F1, PR-AUC & ROC-AUC",
        fontsize=13.5,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(fig_dir / "fig9_metrics_dashboard.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_head_to_head_comparison(
    y_test: np.ndarray, models_data: list[dict], fig_dir: Path
) -> None:
    fig = plt.figure(figsize=(17.5, 10.2))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1.0], hspace=0.36, wspace=0.28)

    # Top-Left: Direct Metric Comparison
    ax_bar = fig.add_subplot(gs[0, 0:2])
    names = [m["short_name"] for m in models_data]
    x = np.arange(len(names))
    w = 0.16
    metrics_spec = [
        ("Accuracy %", [m["acc"] for m in models_data], PALETTE["navy"]),
        ("Precision %", [m["prec"] for m in models_data], PALETTE["amber"]),
        ("Recall %", [m["rec"] for m in models_data], PALETTE["crimson"]),
        ("F1 × 100", [m["f1"] * 100.0 for m in models_data], PALETTE["green"]),
        ("1,784-Sp Top-1 %", [m["sp1"] for m in models_data], PALETTE["purple"]),
    ]
    for idx, (lbl, vals, col) in enumerate(metrics_spec):
        offset = (idx - 2.0) * w
        bars = ax_bar.bar(
            x + offset, vals, width=w, color=col, label=lbl, edgecolor="white"
        )
        for b in bars:
            ax_bar.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.8,
                f"{b.get_height():.1f}",
                ha="center",
                va="bottom",
                fontsize=7.0,
                fontweight="bold",
            )

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(names, fontsize=9.2, fontweight="bold")
    ax_bar.set_ylim(40, 106)
    ax_bar.set_ylabel("Percentage / Scaled Score")
    ax_bar.set_title("A. Direct Head-to-Head Metrics (Same 14,117 Blind Test Images)")
    ax_bar.grid(True, axis="y", linestyle=":", alpha=0.55)
    ax_bar.legend(loc="lower right", ncol=2, fontsize=8.2)

    # Top-Right: FN / FP Counts + Clinical Cost Overlay
    ax_err = fig.add_subplot(gs[0, 2:4])
    w2 = 0.34
    b_fn = ax_err.bar(
        x - w2 / 2,
        [m["fn"] for m in models_data],
        width=w2,
        color=PALETTE["crimson"],
        label="Missed Venomous (FN, Cost = 5)",
    )
    b_fp = ax_err.bar(
        x + w2 / 2,
        [m["fp"] for m in models_data],
        width=w2,
        color=PALETTE["amber"],
        label="False Alarms (FP, Cost = 2)",
    )
    for b in b_fn:
        ax_err.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 12,
            f"{int(b.get_height())}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=PALETTE["crimson"],
        )
    for b in b_fp:
        ax_err.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 12,
            f"{int(b.get_height())}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#B87300",
        )

    ax_err.set_xticks(x)
    ax_err.set_xticklabels(names, fontsize=9.2, fontweight="bold")
    ax_err.set_ylabel("Error Count on Blind Test Set (Lower is Better)")
    ax_err.set_ylim(0, max(m["fp"] for m in models_data) * 1.24)
    ax_err.set_title(
        "B. Clinical Error Reduction: Single Backbones vs. VenoScan Ensemble"
    )
    ax_err.grid(True, axis="y", linestyle=":", alpha=0.55)

    ax_cost = ax_err.twinx()
    ax_cost.spines["right"].set_visible(True)
    costs = [m["cost"] for m in models_data]
    ax_cost.plot(
        x,
        costs,
        color=PALETTE["navy"],
        marker="D",
        markersize=7,
        linewidth=2.4,
        label="Clinical Cost / 1k",
    )
    for xi, cv in zip(x, costs):
        ax_cost.annotate(
            f"Cost: {cv:.1f}",
            (xi, cv),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color=PALETTE["navy"],
        )
    ax_cost.set_ylabel("Clinical Cost / 1k Patients", color=PALETTE["navy"])
    ax_cost.set_ylim(0, max(costs) * 1.35)
    ax_cost.tick_params(axis="y", labelcolor=PALETTE["navy"])

    l1, lb1 = ax_err.get_legend_handles_labels()
    l2, lb2 = ax_cost.get_legend_handles_labels()
    ax_err.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=8.0)

    # Bottom Row: 4-Way Apples-to-Apples Confusion Matrices
    for i, m in enumerate(models_data):
        ax_cm = fig.add_subplot(gs[1, i])
        preds = (m["probs"] >= m["tau"]).astype(int)
        cm = confusion_matrix(y_test, preds, labels=[0, 1])
        cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0

        ax_cm.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
        for s in ax_cm.spines.values():
            s.set_visible(True)
        ax_cm.set_xticks([0, 1])
        ax_cm.set_yticks([0, 1])
        ax_cm.set_xticklabels(["Pred\nHarmless", "Pred\nVenomous"], fontsize=8.8)
        ax_cm.set_yticklabels(["True\nHarmless", "True\nVenomous"], fontsize=8.8)
        ax_cm.set_title(
            f"{m['title']}\nPR-AUC={m['pr']:.4f} | Cost/1k={m['cost']:.1f}",
            fontsize=9.8,
        )

        for r in range(2):
            for c in range(2):
                txt = f"{cm[r, c]:,}\n({cm_pct[r, c]:.1f}%)"
                col = "white" if cm_pct[r, c] > 55 else "#111111"
                ax_cm.text(
                    c,
                    r,
                    txt,
                    ha="center",
                    va="center",
                    color=col,
                    fontsize=10.2,
                    fontweight="bold",
                )

    fig.suptitle(
        "Head-to-Head Comparison: Individual 384px Pure-CNN Backbones vs. VenoScan Dual-CNN Ensemble (Blind Test, n = 14,117)",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )
    plt.savefig(
        fig_dir / "fig12_head_to_head_comparison.png", dpi=300, bbox_inches="tight"
    )
    plt.close(fig)


def plot_system_architecture(fig_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(16.5, 6.8))
    ax.set_xlim(0, 16.5)
    ax.set_ylim(0, 6.8)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_color="white", body_color="#111111"):
        rect = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.06,rounding_size=0.18",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.8,
        )
        ax.add_patch(rect)
        hdr_h = min(0.52, h * 0.34)
        hdr = mpatches.FancyBboxPatch(
            (x, y + h - hdr_h),
            w,
            hdr_h,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=ec,
            edgecolor=ec,
            linewidth=1.0,
        )
        ax.add_patch(hdr)
        ax.text(
            x + w / 2,
            y + h - hdr_h / 2,
            title,
            ha="center",
            va="center",
            color=title_color,
            fontsize=9.3,
            fontweight="bold",
        )
        ax.text(
            x + w / 2,
            y + (h - hdr_h) / 2,
            body,
            ha="center",
            va="center",
            color=body_color,
            fontsize=8.4,
            linespacing=1.35,
        )

    def arrow(x1, y1, x2, y2, color="#333333", ls="-"):
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(
                arrowstyle="-|>,head_width=0.28,head_length=0.45",
                color=color,
                lw=1.8,
                linestyle=ls,
            ),
        )

    box(
        0.3,
        2.35,
        2.15,
        2.1,
        "1. Input Photo(s)",
        "Wild Field Image(s)\nEXIF-Corrected RGB\n(1 or Multi-Angle\nObservation)",
        "#F4F6F9",
        PALETTE["slate"],
    )
    box(
        2.95,
        2.35,
        2.35,
        2.1,
        "2. Localization",
        "YOLOv8m-oiv7\nSnake Box (conf ≥ 0.20)\n58% Avg BG Cut\nFull-Image Fallback",
        "#EBF5FB",
        PALETTE["blue"],
    )
    box(
        5.9,
        3.85,
        3.15,
        2.15,
        "3a. Hero Backbone (80%)",
        "ConvNeXt-V2-Base (89M)\n384×384 + 4-View TTA\nGAP ⊕ Safe-GeM Pooling\nDual Heads (1,784 + Bin)",
        "#FDEDEC",
        PALETTE["crimson"],
    )
    box(
        5.9,
        0.85,
        3.15,
        2.15,
        "3b. Partner Backbone (20%)",
        "EfficientNetV2-M (54M)\n384×384 + 4-View TTA\nGAP ⊕ Safe-GeM Pooling\nDual Heads (1,784 + Bin)",
        "#E8F6F3",
        PALETTE["teal"],
    )
    box(
        9.65,
        2.25,
        3.15,
        2.35,
        "4. VenoScan Calibration",
        "80/20 Logit Ensemble\nPlatt Dual-Head Scaling\n(ECE = 0.0051)\nMulti-Photo Pooling\nOptimal τ* ≈ 0.285 (5:2)",
        "#F4ECF7",
        PALETTE["purple"],
    )
    box(
        9.65,
        0.35,
        3.15,
        1.35,
        "Optional ER Prior (β=0.75)",
        "Bayesian P(country | species)\nBuilt Strictly on Train Split",
        "#FEF9E7",
        PALETTE["amber"],
    )
    box(
        13.35,
        2.05,
        2.85,
        2.75,
        "5. Clinical Triage Output",
        "Venomous Risk Score %\nBinary Triage Verdict\nTop-5 Species + Flags\nEnsemble LayerCAM\n\nTest Acc: 96.55%\nRecall: 94.86% | Cost: 99.0",
        "#EAFAF1",
        PALETTE["green"],
    )

    arrow(2.51, 3.4, 2.89, 3.4)
    arrow(5.36, 3.65, 5.84, 4.92, PALETTE["crimson"])
    arrow(5.36, 3.15, 5.84, 1.92, PALETTE["teal"])
    arrow(9.11, 4.92, 9.59, 3.75, PALETTE["crimson"])
    arrow(9.11, 1.92, 9.59, 3.05, PALETTE["teal"])
    arrow(11.22, 1.76, 11.22, 2.19, PALETTE["amber"], ls="--")
    arrow(12.86, 3.42, 13.29, 3.42, PALETTE["green"])

    fig.suptitle(
        "VenoScan & VenoScan-Geo: End-to-End Pure-CNN Snake Envenomation Triage Architecture",
        fontsize=14,
        fontweight="bold",
        y=0.97,
    )
    plt.savefig(fig_dir / "fig13_system_architecture.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def full_metric_row(
    name: str,
    level: str,
    y_true: np.ndarray,
    probs: np.ndarray,
    tau: float,
    y_sp: np.ndarray | None = None,
    top1: np.ndarray | None = None,
    top5: np.ndarray | None = None,
) -> dict:
    preds = (probs >= tau).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    cost_1k = 1000.0 * (config.FN_COST * fn + config.FP_COST * fp) / len(y_true)
    sp1 = sp5 = "-"
    if y_sp is not None and top1 is not None:
        valid = y_sp >= 0
        sp1 = round(float((top1[valid] == y_sp[valid]).mean()) * 100.0, 2)
        if top5 is not None:
            sp5 = round(
                float((top5[valid] == y_sp[valid, None]).any(axis=1).mean()) * 100.0, 2
            )
    return {
        "Model": name,
        "Level": level,
        "N": int(len(y_true)),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
        "Acc%": round(float(accuracy_score(y_true, preds)) * 100.0, 2),
        "Precision%": round(
            float(precision_score(y_true, preds, zero_division=0)) * 100.0, 2
        ),
        "Recall%": round(
            float(recall_score(y_true, preds, zero_division=0)) * 100.0, 2
        ),
        "Spec%": round(float(tn / max(1, tn + fp)) * 100.0, 2),
        "F1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "PR-AUC": round(float(average_precision_score(y_true, probs)), 4),
        "ROC-AUC": round(float(roc_auc_score(y_true, probs)), 4),
        "ECE": round(compute_ece(y_true, probs), 4),
        "Brier": round(float(brier_score_loss(y_true, probs)), 4),
        "Cost/1k": round(float(cost_1k), 2),
        "SpTop1%": sp1,
        "SpTop5%": sp5,
        "tau*": round(float(tau), 4),
    }


def main():
    preds_dir = config.RESULTS_DIR / "preds"
    fig_dir = config.RESULTS_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    with open(config.SPECIES_MAP_JSON, "r", encoding="utf-8") as f:
        species_map = json.load(f)
    num_species = int(species_map["num_species"])
    ven_mask_np = np.array(species_map["venomous_mask"], dtype=np.float32)

    with open(
        config.RESULTS_DIR / "calibration_params.json", "r", encoding="utf-8"
    ) as f:
        cal_params = json.load(f)

    train_df = pd.read_csv(config.TRAIN_CSV)
    val_df = pd.read_csv(config.VAL_CSV)
    test_df = pd.read_csv(config.TEST_CSV)
    y_test = test_df["venomous"].to_numpy(dtype=np.int64)
    y_sp_test = test_df["species_idx"].to_numpy(dtype=np.int64)

    plot_dataset_eda(train_df, val_df, test_df, fig_dir)

    rows = []
    hist_panels = []
    cached_cal = {}

    for exp_name in ALL_EXPS:
        npz_path = preds_dir / f"{exp_name}_test.npz"
        if not npz_path.exists() or exp_name not in cal_params["models"]:
            continue
        d = np.load(npz_path)
        m_cfg = cal_params["models"][exp_name]
        if m_cfg["dual_head"]:
            probs = apply_dual_head_calibrator(
                d["bin_logit"], d["p_agg"], m_cfg["calibrator"]
            )
        else:
            probs = apply_single_head_calibrator(d["bin_logit"], m_cfg["calibrator"])

        tau = m_cfg["tau_star"]
        cached_cal[exp_name] = (
            probs,
            tau,
            d["sp_top1"] if "sp_top1" in d.files else None,
        )
        rows.append(
            full_metric_row(
                PRETTY_NAMES[exp_name],
                "Image",
                y_test,
                probs,
                tau,
                y_sp_test if m_cfg["dual_head"] else None,
                d["sp_top1"] if "sp_top1" in d.files else None,
                d["sp_top5"] if "sp_top5" in d.files else None,
            )
        )
        if exp_name == "exp2_resnet50":
            hist_panels.append(("Exp 2: ResNet-50 (Baseline)", y_test, probs, tau))
        elif exp_name == "exp6_convnextv2_base_384":
            hist_panels.append(("Exp 6b: ConvNeXt-V2-Base 384", y_test, probs, tau))

    if "ensemble" in cal_params:
        ens = cal_params["ensemble"]
        e6, e7 = ENSEMBLE_EXPS
        w6, w7 = ens["weight_convnext_base"], ens["weight_effnetv2_m"]
        t6 = np.load(preds_dir / f"{e6}_test.npz")
        t7 = np.load(preds_dir / f"{e7}_test.npz")

        bin_test_ens = w6 * t6["bin_logit"] + w7 * t7["bin_logit"]
        sp_test_ens = (
            w6 * t6["sp_logits"].astype(np.float32)
            + w7 * t7["sp_logits"].astype(np.float32)
        ).astype(np.float16)

        # VenoScan (Visual-Only 80/20 Ensemble)
        p_agg_vis, t1_vis, t5_vis = apply_country_prior_to_logits(
            sp_test_ens, test_df["code"], {}, ven_mask_np, beta=0.0
        )
        p_test_vis = apply_dual_head_calibrator(
            bin_test_ens, p_agg_vis, ens["visual_only"]["calibrator"]
        )
        tau_vis_img = ens["visual_only"]["tau_image"]
        tau_vis_obs = ens["visual_only"]["tau_obs"]

        rows.append(
            full_metric_row(
                "VenoScan (80/20 Visual Ensemble)",
                "Image",
                y_test,
                p_test_vis,
                tau_vis_img,
                y_sp_test,
                t1_vis,
                t5_vis,
            )
        )
        hist_panels.append(("VenoScan (80/20 Visual)", y_test, p_test_vis, tau_vis_img))

        y_to, p_to, y_sp_to, t1_to, t5_to = compute_obs_level_eval(
            test_df, p_test_vis, sp_test_ens, None, None, 0.0
        )
        rows.append(
            full_metric_row(
                "VenoScan (80/20 Visual Ensemble)",
                "Observation",
                y_to,
                p_to,
                tau_vis_obs,
                y_sp_to,
                t1_to,
                t5_to,
            )
        )

        # VenoScan-Geo (Ensemble + Bayesian Country Prior)
        country_log_priors = build_country_log_priors(
            train_df, num_species, smoothing=ens["country_prior"]["smoothing"]
        )
        beta = ens["country_prior"]["beta"]
        p_agg_geo, t1_geo, t5_geo = apply_country_prior_to_logits(
            sp_test_ens, test_df["code"], country_log_priors, ven_mask_np, beta=beta
        )
        p_test_geo = apply_dual_head_calibrator(
            bin_test_ens, p_agg_geo, ens["country_prior"]["calibrator"]
        )
        tau_geo_img = ens["country_prior"]["tau_image"]
        tau_geo_obs = ens["country_prior"]["tau_obs"]

        rows.append(
            full_metric_row(
                "VenoScan-Geo (Ensemble + Country)",
                "Image",
                y_test,
                p_test_geo,
                tau_geo_img,
                y_sp_test,
                t1_geo,
                t5_geo,
            )
        )
        hist_panels.append(("VenoScan-Geo (ER Mode)", y_test, p_test_geo, tau_geo_img))

        y_to_g, p_to_g, y_sp_to_g, t1_to_g, t5_to_g = compute_obs_level_eval(
            test_df, p_test_geo, sp_test_ens, test_df["code"], country_log_priors, beta
        )
        rows.append(
            full_metric_row(
                "VenoScan-Geo (Ensemble + Country)",
                "Observation",
                y_to_g,
                p_to_g,
                tau_geo_obs,
                y_sp_to_g,
                t1_to_g,
                t5_to_g,
            )
        )

        # Build 4-Way Head-to-Head Comparison (Fig 12)
        def pack(short_name, title, probs, tau, top1):
            preds = (probs >= tau).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_test, preds, labels=[0, 1]).ravel()
            valid = y_sp_test >= 0
            return {
                "short_name": short_name,
                "title": title,
                "probs": probs,
                "tau": tau,
                "acc": float(accuracy_score(y_test, preds)) * 100.0,
                "prec": float(precision_score(y_test, preds, zero_division=0)) * 100.0,
                "rec": float(recall_score(y_test, preds, zero_division=0)) * 100.0,
                "f1": float(f1_score(y_test, preds, zero_division=0)),
                "pr": float(average_precision_score(y_test, probs)),
                "fn": int(fn),
                "fp": int(fp),
                "cost": 1000.0
                * (config.FN_COST * fn + config.FP_COST * fp)
                / len(y_test),
                "sp1": float((top1[valid] == y_sp_test[valid]).mean()) * 100.0,
            }

        p6, tau6, top1_6 = cached_cal[e6]
        p7, tau7, top1_7 = cached_cal[e7]
        head_to_head = [
            pack("EffNetV2-M\n(384px)", "Exp 7b: EfficientNetV2-M", p7, tau7, top1_7),
            pack(
                "ConvNeXt-V2\nBase (384px)",
                "Exp 6b: ConvNeXt-V2-Base",
                p6,
                tau6,
                top1_6,
            ),
            pack(
                "VenoScan\n(80/20 Ens.)",
                "VenoScan (Visual Ensemble)",
                p_test_vis,
                tau_vis_img,
                t1_vis,
            ),
            pack(
                "VenoScan-Geo\n(Ens.+Prior)",
                "VenoScan-Geo (ER Mode)",
                p_test_geo,
                tau_geo_img,
                t1_geo,
            ),
        ]
        plot_head_to_head_comparison(y_test, head_to_head, fig_dir)

    report_df = pd.DataFrame(rows)
    report_df.to_csv(config.RESULTS_DIR / "full_metrics_report.csv", index=False)

    plot_probability_histograms(hist_panels, fig_dir)
    plot_metrics_dashboard(report_df, fig_dir)
    plot_system_architecture(fig_dir)

    print(
        "\n================ FULL CLINICAL METRICS AUDIT (VENOSCAN / VENOSCAN-GEO) ================"
    )
    cols_show = [
        "Model",
        "Level",
        "TP",
        "FP",
        "FN",
        "TN",
        "Acc%",
        "Precision%",
        "Recall%",
        "Spec%",
        "F1",
        "Cost/1k",
    ]
    print(report_df[cols_show].to_string(index=False))
    print(
        f"\nUpdated full_metrics_report.csv and Figures 7, 8, 9, 12, 13 (300 DPI) in: {fig_dir}"
    )


if __name__ == "__main__":
    main()
