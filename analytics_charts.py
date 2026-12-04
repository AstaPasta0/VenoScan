import config  # Initializes portable paths & local .cache/ first

import os

os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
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

# Complete ISO-2 -> 6 World Regions mapping covering all 176 known countries in test.csv
REGION_MAP = {
    # North America
    "US": "North America", "CA": "North America", "MX": "North America",
    # Latin America & Caribbean
    "AG": "Latin America", "AR": "Latin America", "AW": "Latin America", "BB": "Latin America",
    "BL": "Latin America", "BO": "Latin America", "BQ": "Latin America", "BR": "Latin America",
    "BS": "Latin America", "BZ": "Latin America", "CL": "Latin America", "CO": "Latin America",
    "CR": "Latin America", "CU": "Latin America", "CW": "Latin America", "DM": "Latin America",
    "DO": "Latin America", "EC": "Latin America", "GD": "Latin America", "GF": "Latin America",
    "GP": "Latin America", "GT": "Latin America", "GY": "Latin America", "HN": "Latin America",
    "HT": "Latin America", "JM": "Latin America", "KN": "Latin America", "KY": "Latin America",
    "LC": "Latin America", "MQ": "Latin America", "NI": "Latin America", "PA": "Latin America",
    "PE": "Latin America", "PR": "Latin America", "PY": "Latin America", "SR": "Latin America",
    "SV": "Latin America", "TC": "Latin America", "TT": "Latin America", "UY": "Latin America",
    "VC": "Latin America", "VE": "Latin America", "VG": "Latin America", "VI": "Latin America",
    # Europe
    "AD": "Europe", "AL": "Europe", "AT": "Europe", "AX": "Europe", "BA": "Europe",
    "BE": "Europe", "BG": "Europe", "BY": "Europe", "CH": "Europe", "CY": "Europe",
    "CZ": "Europe", "DE": "Europe", "DK": "Europe", "EE": "Europe", "ES": "Europe",
    "FI": "Europe", "FR": "Europe", "GB": "Europe", "GG": "Europe", "GR": "Europe",
    "HR": "Europe", "HU": "Europe", "IT": "Europe", "JE": "Europe", "LI": "Europe",
    "LT": "Europe", "LU": "Europe", "LV": "Europe", "MC": "Europe", "MD": "Europe",
    "ME": "Europe", "MK": "Europe", "MT": "Europe", "NL": "Europe", "NO": "Europe",
    "PL": "Europe", "PT": "Europe", "RO": "Europe", "RS": "Europe", "RU": "Europe",
    "SE": "Europe", "SI": "Europe", "SK": "Europe", "SM": "Europe", "UA": "Europe",
    "VA": "Europe", "XK": "Europe",
    # Africa
    "AO": "Africa", "BF": "Africa", "BI": "Africa", "BJ": "Africa", "BW": "Africa",
    "CD": "Africa", "CF": "Africa", "CG": "Africa", "CI": "Africa", "CM": "Africa",
    "CV": "Africa", "DJ": "Africa", "DZ": "Africa", "EG": "Africa", "EH": "Africa",
    "ER": "Africa", "ET": "Africa", "GA": "Africa", "GH": "Africa", "GM": "Africa",
    "GN": "Africa", "GQ": "Africa", "KE": "Africa", "KM": "Africa", "LR": "Africa",
    "LS": "Africa", "LY": "Africa", "MA": "Africa", "MG": "Africa", "ML": "Africa",
    "MR": "Africa", "MU": "Africa", "MW": "Africa", "MZ": "Africa", "NA": "Africa",
    "NE": "Africa", "NG": "Africa", "RE": "Africa", "RW": "Africa", "SC": "Africa",
    "SD": "Africa", "SL": "Africa", "SN": "Africa", "SO": "Africa", "SS": "Africa",
    "ST": "Africa", "SZ": "Africa", "TD": "Africa", "TG": "Africa", "TN": "Africa",
    "TZ": "Africa", "UG": "Africa", "YT": "Africa", "ZA": "Africa", "ZM": "Africa",
    "ZW": "Africa",
    # Asia & Middle East
    "AE": "Asia", "AF": "Asia", "AM": "Asia", "AZ": "Asia", "BD": "Asia", "BH": "Asia",
    "BN": "Asia", "BT": "Asia", "CN": "Asia", "GE": "Asia", "HK": "Asia", "ID": "Asia",
    "IL": "Asia", "IN": "Asia", "IQ": "Asia", "IR": "Asia", "JO": "Asia", "JP": "Asia",
    "KG": "Asia", "KH": "Asia", "KP": "Asia", "KR": "Asia", "KW": "Asia", "KZ": "Asia",
    "LA": "Asia", "LB": "Asia", "LK": "Asia", "MM": "Asia", "MN": "Asia", "MO": "Asia",
    "MV": "Asia", "MY": "Asia", "NP": "Asia", "OM": "Asia", "PH": "Asia", "PK": "Asia",
    "PS": "Asia", "QA": "Asia", "SA": "Asia", "SG": "Asia", "SY": "Asia", "TH": "Asia",
    "TJ": "Asia", "TL": "Asia", "TM": "Asia", "TR": "Asia", "TW": "Asia", "UZ": "Asia",
    "VN": "Asia", "YE": "Asia",
    # Oceania
    "AS": "Oceania", "AU": "Oceania", "FJ": "Oceania", "FM": "Oceania", "GU": "Oceania",
    "MP": "Oceania", "NC": "Oceania", "NZ": "Oceania", "PG": "Oceania", "PW": "Oceania",
    "SB": "Oceania", "TO": "Oceania", "VU": "Oceania", "WF": "Oceania", "WS": "Oceania",
}


def _parse_ci_str(s: str) -> tuple[float, float, float]:
    m = re.match(r"([0-9.]+)\s*\[([0-9.]+),\s*([0-9.]+)\]", str(s).strip())
    if not m:
        raise ValueError(f"Could not parse CI string: {s}")
    return float(m.group(1)), float(m.group(2)), float(m.group(3))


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
        1, len(panels), figsize=(4.45 * len(panels), 4.8), gridspec_kw={"wspace": 0.22}
    )
    if len(panels) == 1:
        axes = [axes]

    bins = np.linspace(0.0, 1.0, 36)
    for idx, (ax, (title, y_true, probs, tau)) in enumerate(zip(axes, panels)):
        p_harm = probs[y_true == 0]
        p_ven = probs[y_true == 1]
        ax.hist(
            p_harm,
            bins=bins,
            density=True,
            alpha=0.64,
            color=PALETTE["teal"],
            edgecolor="white",
            linewidth=0.4,
            label=f"True Harmless ({len(p_harm):,})",
        )
        ax.hist(
            p_ven,
            bins=bins,
            density=True,
            alpha=0.66,
            color=PALETTE["crimson"],
            edgecolor="white",
            linewidth=0.4,
            label=f"True Venomous ({len(p_ven):,})",
        )
        ax.axvline(
            tau,
            color=PALETTE["navy"],
            linestyle="--",
            linewidth=2.0,
            label=f"Clinical \u03c4* = {tau:.3f}",
        )
        ax.set_yscale("log")
        ax.set_xlim(-0.02, 1.02)
        ax.set_xlabel("Calibrated Risk P(Venomous)", fontsize=9.4, fontweight="bold")
        if idx == 0:
            ax.set_ylabel("Density (Log Scale)", fontsize=9.8, fontweight="bold")
        ax.set_title(title, fontsize=9.7, fontweight="bold", pad=8)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(fontsize=7.6, loc="upper center")

    fig.suptitle(
        "Predicted Risk-Score Separation Progression: Baseline \u2192 Mode 1 (Single-Photo) \u2192 Mode 2 (Multi-Angle) \u2192 Mode 4 (Full ER)",
        fontsize=13.0,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(top=0.83, bottom=0.14, left=0.05, right=0.99, wspace=0.22)
    plt.savefig(
        fig_dir / "fig8_probability_histograms.png", dpi=300, bbox_inches="tight"
    )
    plt.close(fig)


def plot_metrics_dashboard(report_df: pd.DataFrame, fig_dir: Path) -> None:
    short_labels = [
        "1. Custom CNN (Scratch)",
        "2. ResNet-50 (Raw)",
        "3. CNX2-Tiny (Raw)",
        "4. CNX2-Tiny (YOLO)",
        "5. CNX2-Tiny (Dual+GeM)",
        "6a. CNX2-Base (224)",
        "6b. CNX2-Base (384)",
        "7a. EffV2-M (224)",
        "7b. EffV2-M (384)",
        "Mode 1: VenoScan Base",
        "Mode 2: VenoScan + Multi-Angle",
        "Mode 3: VenoScan-Geo",
        "Mode 4: VenoScan-Geo + Multi-Angle",
    ]
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(16.8, 11.4),
        gridspec_kw={"height_ratios": [1.12, 1.0], "hspace": 0.50},
    )
    ax1, ax2 = axes
    x = np.arange(len(report_df))
    w = 0.20

    ax1.axvspan(8.5, 12.5, color="#ECFDF5", alpha=0.65, zorder=0)
    ax1.bar(
        x - 1.5 * w,
        report_df["Acc%"],
        width=w * 0.92,
        color=PALETTE["navy"],
        alpha=0.92,
        label="Accuracy (%)",
    )
    ax1.bar(
        x - 0.5 * w,
        report_df["Precision%"],
        width=w * 0.92,
        color=PALETTE["amber"],
        alpha=0.92,
        label="Precision (%)",
    )
    b3 = ax1.bar(
        x + 0.5 * w,
        report_df["Recall%"],
        width=w * 0.92,
        color=PALETTE["crimson"],
        alpha=0.94,
        label="Venomous Recall (%)",
    )
    ax1.bar(
        x + 1.5 * w,
        report_df["Spec%"],
        width=w * 0.92,
        color=PALETTE["teal"],
        alpha=0.90,
        label="Specificity (%)",
    )

    ax1.text(
        10.5,
        105.5,
        "4 Final VenoScan Deployment Modes",
        ha="center",
        va="center",
        fontsize=9.2,
        fontweight="bold",
        color="#047857",
        bbox=dict(
            boxstyle="round,pad=0.22", facecolor="white", edgecolor="#047857", lw=0.95
        ),
    )

    for bar in b3:
        val = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 1.1,
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color=PALETTE["crimson"],
            bbox=dict(
                boxstyle="round,pad=0.06",
                facecolor="white",
                edgecolor="none",
                alpha=0.88,
            ),
            zorder=6,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(
        short_labels, fontsize=8.4, fontweight="bold", rotation=18, ha="right"
    )
    ax1.set_ylim(25, 111)
    ax1.set_ylabel("Percentage (%)", fontsize=10.4, fontweight="bold")
    ax1.set_title(
        "A. Complete Classification Metrics Across All 13 Configs & Mode 1\u2013Mode 4 (Blind Test Set)",
        fontsize=11.8,
        fontweight="bold",
        pad=10,
    )
    ax1.grid(True, axis="y", linestyle=":", alpha=0.55)
    ax1.legend(loc="lower right", ncol=4, fontsize=8.8)

    ax2.axvspan(8.5, 12.5, color="#ECFDF5", alpha=0.65, zorder=0)
    ax2.plot(
        x,
        report_df["ROC-AUC"],
        marker="o",
        linewidth=2.3,
        markersize=6.0,
        color=PALETTE["navy"],
        label="ROC-AUC",
    )
    ax2.plot(
        x,
        report_df["PR-AUC"],
        marker="s",
        linewidth=2.4,
        markersize=6.0,
        color=PALETTE["green"],
        label="PR-AUC (Primary)",
    )
    ax2.plot(
        x,
        report_df["F1"],
        marker="^",
        linewidth=2.3,
        markersize=6.2,
        color=PALETTE["crimson"],
        label="Venomous F1-Score",
    )

    for xi, (f1v, prv) in enumerate(zip(report_df["F1"], report_df["PR-AUC"])):
        if xi == 0:
            ax2.text(
                xi,
                f1v + 0.026,
                f"{f1v:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
                color=PALETTE["crimson"],
            )
            ax2.text(
                xi,
                prv - 0.030,
                f"{prv:.3f}",
                ha="center",
                va="top",
                fontsize=7.6,
                fontweight="bold",
                color=PALETTE["green"],
            )
        else:
            if xi in (6, 9, 10, 11, 12):
                ax2.text(
                    xi,
                    prv - 0.022,
                    f"{prv:.3f}",
                    ha="center",
                    va="top",
                    fontsize=7.5,
                    fontweight="bold",
                    color=PALETTE["green"],
                    bbox=dict(
                        boxstyle="round,pad=0.06",
                        facecolor="white",
                        edgecolor="none",
                        alpha=0.84,
                    ),
                )
            else:
                ax2.text(
                    xi,
                    prv + 0.022,
                    f"{prv:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    fontweight="bold",
                    color=PALETTE["green"],
                    bbox=dict(
                        boxstyle="round,pad=0.06",
                        facecolor="white",
                        edgecolor="none",
                        alpha=0.84,
                    ),
                )
            ax2.text(
                xi,
                f1v - 0.028,
                f"{f1v:.3f}",
                ha="center",
                va="top",
                fontsize=7.5,
                fontweight="bold",
                color=PALETTE["crimson"],
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels(
        short_labels, fontsize=8.4, fontweight="bold", rotation=18, ha="right"
    )
    ax2.set_ylim(0.28, 1.07)
    ax2.set_ylabel("Score (0.0 \u2013 1.0)", fontsize=10.4, fontweight="bold")
    ax2.set_title(
        "B. F1-Score, PR-AUC, and ROC-AUC Trajectory Across the Ablation Ladder & Mode 1\u2013Mode 4",
        fontsize=11.8,
        fontweight="bold",
        pad=10,
    )
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(loc="lower right", fontsize=9.2)

    fig.suptitle(
        "Comprehensive Performance Dashboard: Accuracy, Precision, Recall, Specificity, F1, PR-AUC & ROC-AUC",
        fontsize=13.8,
        fontweight="bold",
        y=0.985,
    )
    plt.savefig(fig_dir / "fig9_metrics_dashboard.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_head_to_head_comparison(models_data: list[dict], fig_dir: Path) -> None:
    fig = plt.figure(figsize=(18.8, 14.8))
    gs = fig.add_gridspec(
        3,
        6,
        height_ratios=[1.22, 0.95, 0.95],
        hspace=0.40,
        wspace=0.34,
    )

    # Top-Left: Grouped Metrics Across 6 Configs
    ax_bar = fig.add_subplot(gs[0, 0:3])
    names = [m["short_name"] for m in models_data]
    x = np.arange(len(names))
    w = 0.16
    metrics_spec = [
        ("Accuracy %", [m["acc"] for m in models_data], PALETTE["navy"]),
        ("Precision %", [m["prec"] for m in models_data], PALETTE["amber"]),
        ("Recall %", [m["rec"] for m in models_data], PALETTE["crimson"]),
        ("F1 \u00d7 100", [m["f1"] * 100.0 for m in models_data], PALETTE["green"]),
        ("1,784-Sp Top-1 %", [m["sp1"] for m in models_data], PALETTE["purple"]),
    ]
    ax_bar.axvspan(1.5, 5.5, color="#ECFDF5", alpha=0.60, zorder=0)
    for idx, (lbl, vals, col) in enumerate(metrics_spec):
        offset = (idx - 2.0) * w
        bars = ax_bar.bar(
            x + offset, vals, width=w * 0.92, color=col, alpha=0.92, label=lbl, edgecolor="white"
        )
        for b, v in zip(bars, vals):
            ax_bar.text(
                b.get_x() + b.get_width() / 2,
                v + 0.8,
                f"{v + 1e-9:.1f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
                fontweight="bold",
                color=col,
                bbox=dict(
                    boxstyle="round,pad=0.04",
                    facecolor="white",
                    edgecolor="none",
                    alpha=0.86,
                ),
            )

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(names, fontsize=8.4, fontweight="bold")
    ax_bar.set_ylim(42, 106)
    ax_bar.set_ylabel("Percentage / Scaled Score", fontsize=10.0, fontweight="bold")
    ax_bar.set_title(
        "A. Direct Head-to-Head Metrics: Single Backbones vs. Mode 1\u2013Mode 4",
        fontsize=11.3,
        fontweight="bold",
        pad=10,
    )
    ax_bar.grid(True, axis="y", linestyle=":", alpha=0.55)
    ax_bar.legend(loc="lower right", ncol=2, fontsize=8.0)

    # Top-Right: Normalized Error Rates per 1,000 Encounters + Pill-Badged Cost/1k
    ax_err = fig.add_subplot(gs[0, 3:6])
    ax_err.axvspan(1.5, 5.5, color="#ECFDF5", alpha=0.60, zorder=0)
    fn_1k = [1000.0 * m["fn"] / m["n"] for m in models_data]
    fp_1k = [1000.0 * m["fp"] / m["n"] for m in models_data]
    costs = [m["cost"] for m in models_data]

    w2 = 0.34
    b_fn = ax_err.bar(
        x - w2 / 2,
        fn_1k,
        width=w2,
        color=PALETTE["crimson"],
        alpha=0.92,
        label="Missed Venomous / 1k (FN, Cost = 5)",
    )
    b_fp = ax_err.bar(
        x + w2 / 2,
        fp_1k,
        width=w2,
        color=PALETTE["amber"],
        alpha=0.92,
        label="False Alarms / 1k (FP, Cost = 2)",
    )
    for b, v in zip(b_fn, fn_1k):
        ax_err.text(
            b.get_x() + b.get_width() / 2,
            v + 1.2,
            f"{v:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color=PALETTE["crimson"],
        )
    for b, v in zip(b_fp, fp_1k):
        ax_err.text(
            b.get_x() + b.get_width() / 2,
            v + 1.2,
            f"{v:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color="#B45309",
        )

    ax_err.set_xticks(x)
    ax_err.set_xticklabels(names, fontsize=8.4, fontweight="bold")
    ax_err.set_ylabel("Error Rate per 1,000 Encounters (Lower is Better)", fontsize=10.0, fontweight="bold")
    ax_err.set_ylim(0, 108)
    ax_err.set_title(
        "B. Normalized Error Rates & Clinical Cost Drop (Per 1,000 Encounters)",
        fontsize=11.3,
        fontweight="bold",
        pad=10,
    )
    ax_err.grid(True, axis="y", linestyle=":", alpha=0.55)

    ax_cost = ax_err.twinx()
    ax_cost.spines["top"].set_visible(False)
    ax_cost.spines["right"].set_visible(True)
    ax_cost.plot(
        x,
        costs,
        color=PALETTE["navy"],
        marker="D",
        markersize=7,
        linewidth=2.5,
        label="Clinical Cost / 1k (Right Axis)",
        zorder=7,
    )
    for xi, cv in zip(x, costs):
        ax_cost.text(
            xi,
            cv + 14.5,
            f"{cv:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color=PALETTE["navy"],
            bbox=dict(
                boxstyle="round,pad=0.20",
                facecolor="white",
                edgecolor=PALETTE["navy"],
                lw=0.9,
                alpha=0.96,
            ),
            zorder=9,
        )
    ax_cost.set_ylabel("Clinical Cost / 1k Encounters (5\u00b7FN + 2\u00b7FP)", color=PALETTE["navy"], fontsize=10.0, fontweight="bold")
    ax_cost.set_ylim(0, 320)
    ax_cost.tick_params(axis="y", labelcolor=PALETTE["navy"])

    l1, lb1 = ax_err.get_legend_handles_labels()
    l2, lb2 = ax_cost.get_legend_handles_labels()
    ax_err.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=7.8)

    # Rows 2 & 3: 2x3 Grid of 6 Spacious Confusion Matrices
    for i, m in enumerate(models_data):
        row_idx = 1 if i < 3 else 2
        col_start = (i % 3) * 2
        ax_cm = fig.add_subplot(gs[row_idx, col_start : col_start + 2])
        y_arr = m["y_true"]
        preds = (m["probs"] >= m["tau"]).astype(int)
        cm = confusion_matrix(y_arr, preds, labels=[0, 1])
        cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0

        im = ax_cm.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
        for s in ax_cm.spines.values():
            s.set_visible(True)
            s.set_edgecolor("#475569")
        ax_cm.set_xticks([0, 1])
        ax_cm.set_yticks([0, 1])
        ax_cm.set_xticklabels(["Pred\nHarmless", "Pred\nVenomous"], fontsize=9.0, fontweight="bold")
        ax_cm.set_yticklabels(["True\nHarmless", "True\nVenomous"], fontsize=9.0, fontweight="bold")
        ax_cm.set_title(
            f"{m['title']}\nAcc={m['acc']:.2f}% | Rec={m['rec']:.1f}% | FN={m['fn']} | Cost/1k={m['cost']:.1f}",
            fontsize=9.6,
            fontweight="bold",
            pad=8,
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
                    fontsize=10.8,
                    fontweight="bold",
                )
        fig.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)

    fig.suptitle(
        "Head-to-Head Comparison: Individual 384px Pure-CNN Backbones vs. All 4 VenoScan Deployment Modes (Blind Test)",
        fontsize=14.2,
        fontweight="bold",
        y=0.985,
    )
    plt.savefig(
        fig_dir / "fig12_head_to_head_comparison.png", dpi=300, bbox_inches="tight"
    )
    plt.close(fig)


def plot_system_architecture(fig_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(16.8, 8.2))
    ax.set_xlim(0, 16.8)
    ax.set_ylim(0, 8.2)
    ax.axis("off")

    def draw_card(x, y, w, h, title, body, hdr_col, bg_col, title_fs=9.4, body_fs=8.05):
        box = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.06,rounding_size=0.18",
            facecolor=bg_col,
            edgecolor=hdr_col,
            linewidth=1.8,
            zorder=2,
        )
        ax.add_patch(box)
        hh = 0.50
        hdr = FancyBboxPatch(
            (x, y + h - hh),
            w,
            hh,
            boxstyle="round,pad=0.06,rounding_size=0.18",
            facecolor=hdr_col,
            edgecolor=hdr_col,
            linewidth=1.0,
            zorder=3,
        )
        ax.add_patch(hdr)
        ax.text(
            x + w / 2,
            y + h - hh / 2,
            title,
            ha="center",
            va="center",
            color="white",
            fontsize=title_fs,
            fontweight="bold",
            zorder=4,
        )
        ax.text(
            x + w / 2,
            y + (h - hh) / 2,
            body,
            ha="center",
            va="center",
            color="#1A202C",
            fontsize=body_fs,
            linespacing=1.32,
            zorder=4,
        )

    def arrow(x1, y1, x2, y2, col="#334155", lw=1.8, ls="-"):
        ax.add_patch(
            FancyArrowPatch(
                (x1, y1),
                (x2, y2),
                arrowstyle="-|>",
                mutation_scale=14,
                color=col,
                linewidth=lw,
                linestyle=ls,
                zorder=5,
            )
        )

    ax.text(
        8.4,
        7.88,
        "VenoScan & VenoScan-Geo: End-to-End Pure-CNN Clinical Snakebite Triage Architecture",
        ha="center",
        va="center",
        fontsize=14.3,
        fontweight="bold",
        color="#0F172A",
    )
    ax.text(
        8.4,
        7.52,
        "Stage-1 Localization, 80/20 Dual-Head Pure-CNN Ensemble, Multi-Angle & 209-Country Priors, and Signed Ensemble LayerCAM",
        ha="center",
        va="center",
        fontsize=9.7,
        color="#475569",
    )

    draw_card(
        0.35,
        3.45,
        2.35,
        2.50,
        "1. Field Input",
        "1 Photo (Single-Photo)\nor 2\u20136 Angles (Multi-Angle)\nEXIF-Corrected RGB\n\nOptional: ISO-2 Country\n(209 Supported Countries)",
        "#475569",
        "#F8FAFC",
    )
    draw_card(
        3.15,
        3.45,
        2.70,
        2.50,
        "2. Stage-1 Localization",
        "YOLOv8m-oiv7 @ 512px RGB\n(Exact Train\u2013Serve Parity)\n\u2022 Snake conf \u2265 0.20 \u2192 +15%\n  safety-margin crop (58% cut)\n\u2022 Camouflaged \u2192 Full frame\n\u2022 Non-Snake Gate (conf \u2265 0.65)",
        "#1D6FA5",
        "#EFF6FF",
    )
    draw_card(
        6.30,
        4.85,
        3.20,
        1.70,
        "3a. Hero Pure-CNN (80%)",
        "ConvNeXt-V2-Base (88.7M)\n384\u00d7384 + 4-View TTA\nGAP \u2295 Safe-GeM (2,048-d)\nDual Heads: 1,784-Sp + Binary",
        "#B91C1C",
        "#FEF2F2",
    )
    draw_card(
        6.30,
        2.85,
        3.20,
        1.70,
        "3b. Partner Pure-CNN (20%)",
        "EfficientNetV2-M (54.1M)\n384\u00d7384 + 4-View TTA\nGAP \u2295 Safe-GeM (2,560-d)\nDual Heads: 1,784-Sp + Binary",
        "#0F766E",
        "#F0FDFA",
    )
    draw_card(
        9.95,
        3.65,
        3.15,
        2.50,
        "4. Calibration & Pooling",
        "80/20 Logit Fusion\nDual-Head Platt Scaling\n(ECE = 0.0051 | Brier = 0.0226)\n\u2022 Multi-Angle Pooling (M \u2265 2):\n  Prob-Mean Risk + Logit-Mean Sp\n\u2022 Bayes Cutoff \u03c4* \u2248 0.285 (5:2)",
        "#6D28D9",
        "#F5F3FF",
    )
    draw_card(
        9.95,
        1.85,
        3.15,
        1.35,
        "Optional: VenoScan-Geo",
        "209-Country Bayesian Prior\nlog P(country | species), \u03b1 = 2.0\n\u03b2 = 0.75 (Fit Strictly on Train)",
        "#D97706",
        "#FFFBEB",
    )
    draw_card(
        13.55,
        3.65,
        2.95,
        2.50,
        "5. Clinical Triage Output",
        "Calibrated Venom Risk (%)\nBinary Verdict (VENOM / HARM)\nTop-5 Species + Venom Profile\n(3-Tier species_kb.py)\nSigned Dual-Backbone LayerCAM\n(65% CNX2-S3 + 35% EffV2-bn2)",
        "#047857",
        "#ECFDF5",
    )

    # Overhead non-crossing Signed LayerCAM arc from Stage 3a/3b to Stage 5
    ax.plot([9.56, 9.68, 9.68], [3.70, 3.70, 6.62], color="#047857", lw=1.4, ls=":", zorder=4)
    ax.plot([7.90, 9.68], [6.62, 6.62], color="#047857", lw=1.4, ls=":", zorder=4)
    ax.annotate(
        "",
        xy=(15.02, 6.22),
        xytext=(7.90, 6.62),
        arrowprops=dict(
            arrowstyle="-|>",
            color="#047857",
            lw=1.8,
            ls="--",
            connectionstyle="arc3,rad=-0.12",
        ),
        zorder=5,
    )
    ax.text(
        11.48,
        6.98,
        "Signed Dual-Backbone LayerCAM Gradients (65% ConvNeXt-V2 Stage-3 24\u00d724 + 35% EffNetV2-M bn2)",
        ha="center",
        va="center",
        fontsize=8.1,
        fontweight="bold",
        color="#047857",
        bbox=dict(
            boxstyle="round,pad=0.22", facecolor="#ECFDF5", edgecolor="#047857", lw=0.95
        ),
        zorder=6,
    )

    # Bottom 4-Mode Verified Metrics Strip
    modes_bar = FancyBboxPatch(
        (0.35, 0.22),
        16.15,
        1.28,
        boxstyle="round,pad=0.06,rounding_size=0.16",
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        linewidth=1.4,
        zorder=2,
    )
    ax.add_patch(modes_bar)
    ax.text(
        8.42,
        1.26,
        "4 Verified VenoScan Deployment Modes on Official SnakeCLEF 2023 Blind Test Split",
        ha="center",
        va="center",
        fontsize=9.8,
        fontweight="bold",
        color="#0F172A",
        zorder=3,
    )

    mode_cards = [
        (
            "Mode 1: VenoScan Base",
            "Single-Photo, Visual",
            "93.92% Acc | 90.21% Rec | 58.53% Sp1 | Cost 175.67",
            "#10B981",
        ),
        (
            "Mode 2: VenoScan + Multi-Angle",
            "Visual Sighting",
            "94.88% Acc | 92.42% Rec | 64.44% Sp1 | Cost 146.49",
            "#047857",
        ),
        (
            "Mode 3: VenoScan-Geo",
            "Single-Photo + Country",
            "95.63% Acc | 92.91% Rec | 71.59% Sp1 | Cost 126.51",
            "#EA580C",
        ),
        (
            "Mode 4: VenoScan-Geo + Multi-Angle",
            "Full ER",
            "96.55% Acc | 94.86% Rec | 76.42% Sp1 | Cost 99.03",
            "#B91C1C",
        ),
    ]
    for i, (m_title, m_sub, m_met, m_col) in enumerate(mode_cards):
        mx = 0.55 + i * 3.98
        mb = FancyBboxPatch(
            (mx, 0.34),
            3.80,
            0.72,
            boxstyle="round,pad=0.03,rounding_size=0.10",
            facecolor="white",
            edgecolor=m_col,
            linewidth=1.4,
            zorder=3,
        )
        ax.add_patch(mb)
        ax.text(
            mx + 1.90,
            0.86,
            f"{m_title} ({m_sub})",
            ha="center",
            va="center",
            fontsize=7.35,
            fontweight="bold",
            color=m_col,
            zorder=4,
        )
        ax.text(
            mx + 1.90,
            0.54,
            m_met,
            ha="center",
            va="center",
            fontsize=7.05,
            color="#1E293B",
            fontweight="bold",
            zorder=4,
        )

    arrow(2.76, 4.70, 3.09, 4.70, "#334155")
    arrow(5.91, 5.05, 6.24, 5.58, "#B91C1C")
    arrow(5.91, 4.35, 6.24, 3.78, "#0F766E")
    arrow(9.56, 5.58, 9.89, 5.05, "#B91C1C")
    arrow(9.56, 3.78, 9.89, 4.35, "#0F766E")
    arrow(11.52, 3.26, 11.52, 3.59, "#D97706", ls="--")
    arrow(13.16, 4.90, 13.49, 4.90, "#047857")

    plt.savefig(fig_dir / "fig13_system_architecture.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_venoscan_4mode_matrix(
    report_df: pd.DataFrame, ci_df: pd.DataFrame, fig_dir: Path
) -> None:
    modes = report_df.tail(4).reset_index(drop=True)
    ci_map = {r["Model"]: r for _, r in ci_df.iterrows()}

    fig = plt.figure(figsize=(17.2, 6.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.16, 1.34], wspace=0.22)

    # Panel A: 2x2 Deployment Mode Factorial Matrix
    ax0 = fig.add_subplot(gs[0, 0])
    cost_mat = np.array(
        [
            [float(modes.loc[0, "Cost/1k"]), float(modes.loc[2, "Cost/1k"])],
            [float(modes.loc[1, "Cost/1k"]), float(modes.loc[3, "Cost/1k"])],
        ]
    )
    sp1_mat = np.array(
        [
            [float(modes.loc[0, "SpTop1%"]), float(modes.loc[2, "SpTop1%"])],
            [float(modes.loc[1, "SpTop1%"]), float(modes.loc[3, "SpTop1%"])],
        ]
    )
    rec_mat = np.array(
        [
            [float(modes.loc[0, "Recall%"]), float(modes.loc[2, "Recall%"])],
            [float(modes.loc[1, "Recall%"]), float(modes.loc[3, "Recall%"])],
        ]
    )
    acc_mat = np.array(
        [
            [float(modes.loc[0, "Acc%"]), float(modes.loc[2, "Acc%"])],
            [float(modes.loc[1, "Acc%"]), float(modes.loc[3, "Acc%"])],
        ]
    )
    titles = [
        [
            "Mode 1: VenoScan Base\n(Single-Photo, Visual)",
            "Mode 3: VenoScan-Geo\n(Single-Photo + Country)",
        ],
        [
            "Mode 2: VenoScan\n+ Multi-Angle (Visual)",
            "Mode 4: VenoScan-Geo\n+ Multi-Angle (Full ER)",
        ],
    ]
    base_cost = cost_mat[0, 0]
    base_sp1 = sp1_mat[0, 0]
    deltas = [
        [
            "Ref. Baseline (\u03c4* = 0.255)",
            f"\u2212{100.0 * (base_cost - cost_mat[0, 1]) / base_cost:.1f}% Cost | +{sp1_mat[0, 1] - base_sp1:.1f} pp Sp1",
        ],
        [
            f"\u2212{100.0 * (base_cost - cost_mat[1, 0]) / base_cost:.1f}% Cost | +{sp1_mat[1, 0] - base_sp1:.1f} pp Sp1",
            f"\u2212{100.0 * (base_cost - cost_mat[1, 1]) / base_cost:.1f}% Cost | +{sp1_mat[1, 1] - base_sp1:.1f} pp Sp1",
        ],
    ]

    im0 = ax0.imshow(cost_mat, cmap="RdYlGn_r", vmin=82, vmax=192, aspect="auto")
    ax0.set_xticks([0, 1])
    ax0.set_xticklabels(
        [
            "Visual-Only\n(No Location Required)",
            "+Geolocation Prior\n(209 Countries, \u03b2 = 0.75)",
        ],
        fontsize=9.6,
        fontweight="bold",
    )
    ax0.set_yticks([0, 1])
    ax0.set_yticklabels(
        ["Single-Photo\n(n = 14,117)", "Multi-Angle\n(n = 7,816)"],
        fontsize=9.6,
        fontweight="bold",
    )
    ax0.axhline(0.5, color="white", lw=3.0)
    ax0.axvline(0.5, color="white", lw=3.0)
    for r in range(2):
        for c in range(2):
            v = cost_mat[r, c]
            tc = "white" if (v < 108 or v > 170) else "#0F172A"
            ax0.text(
                c,
                r,
                f"{titles[r][c]}\n\n"
                f"Cost/1k: {v:.2f}\n"
                f"Acc: {acc_mat[r, c]:.2f}% | Rec: {rec_mat[r, c]:.2f}%\n"
                f"1,784-Sp Top-1: {sp1_mat[r, c]:.2f}%\n"
                f"[{deltas[r][c]}]",
                ha="center",
                va="center",
                fontsize=7.9,
                fontweight="bold",
                color=tc,
                linespacing=1.26,
            )
    for sp in ax0.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("#CBD5E1")
    fig.colorbar(im0, ax=ax0, fraction=0.046, pad=0.04, label="Clinical Cost / 1k")
    ax0.set_title(
        "A. 2\u00d72 Deployment Mode Factorial Matrix\n(Color = Clinical Cost/1k, Lower is Better)",
        fontsize=11.3,
        fontweight="bold",
        pad=10,
    )

    # Panel B: Grouped Bars + Exact 95% Paired Bootstrap CI Error Bars
    ax1 = fig.add_subplot(gs[0, 1])
    mode_keys = [
        ("Mode 1:\nVenoScan Base", "VenoScan (Visual, Image)", 0),
        ("Mode 2:\n+ Multi-Angle", "VenoScan (Visual, Obs)", 1),
        ("Mode 3:\nVenoScan-Geo", "VenoScan-Geo (ER, Image)", 2),
        ("Mode 4:\nGeo + Multi-Angle", "VenoScan-Geo (ER, Obs)", 3),
    ]
    x = np.arange(len(mode_keys))
    w = 0.165
    metrics_spec = [
        ("Acc%", "Accuracy % (95% CI)", "#1B365D", "Acc% (95% CI)"),
        ("Recall%", "Venomous Recall % (95% CI)", "#C0392B", "Recall% (95% CI)"),
        ("Spec%", "Specificity %", "#008080", None),
        ("SpTop1%", "1,784-Sp Top-1 %", "#7B4F9D", None),
        ("SpTop5%", "1,784-Sp Top-5 %", "#E69F00", None),
    ]
    offs = np.linspace(-2 * w, 2 * w, len(metrics_spec))
    for (col, lbl, color, ci_col), off in zip(metrics_spec, offs):
        vals = [float(modes.loc[idx, col]) for _, _, idx in mode_keys]
        yerr = None
        hi_pads = [0.7] * len(vals)
        if ci_col:
            lo_e, hi_e = [], []
            for k_i, (_, ckey, _) in enumerate(mode_keys):
                pt, lo, hi = _parse_ci_str(ci_map[ckey][ci_col])
                lo_e.append(max(0.0, pt - lo))
                hi_e.append(max(0.0, hi - pt))
                hi_pads[k_i] = max(0.0, hi - pt) + 0.8
            yerr = [lo_e, hi_e]
        bars = ax1.bar(
            x + off,
            vals,
            width=w * 0.92,
            color=color,
            alpha=0.92,
            label=lbl,
            yerr=yerr,
            capsize=2.6,
            error_kw=dict(lw=1.05, ecolor="#1E293B"),
        )
        for b, v, hp in zip(bars, vals, hi_pads):
            ax1.text(
                b.get_x() + b.get_width() / 2,
                v + hp,
                f"{v + 1e-9:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                fontweight="bold",
                color=color,
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels([k[0] for k in mode_keys], fontsize=9.2, fontweight="bold")
    ax1.set_ylim(50, 112)
    ax1.set_ylabel("Percentage (%)", fontsize=10.4, fontweight="bold")
    ax1.set_title(
        "B. Metric Progression Across Modes 1\u20134\n(Error Bars = Exact 95% Paired Bootstrap CI, B = 1,000)",
        fontsize=11.3,
        fontweight="bold",
        pad=10,
    )
    ax1.grid(True, axis="y", linestyle=":", alpha=0.55)
    ax1.legend(loc="upper center", ncol=3, fontsize=7.9)

    fig.suptitle(
        "VenoScan 4-Mode Clinical Deployment Matrix: Single-Photo vs. Multi-Angle \u00d7 Visual-Only vs. Geolocation",
        fontsize=13.6,
        fontweight="bold",
        y=0.985,
    )
    plt.savefig(
        fig_dir / "fig14_venoscan_4mode_matrix.png", dpi=300, bbox_inches="tight"
    )
    plt.close(fig)


def plot_multi_angle_and_platt(
    test_df: pd.DataFrame,
    cal_params: dict,
    p_test_vis: np.ndarray,
    p_test_geo: np.ndarray,
    sp_test_ens: np.ndarray,
    country_log_priors: dict[str, np.ndarray],
    beta: float,
    tau_vis_obs: float,
    tau_geo_obs: float,
    fig_dir: Path,
) -> None:
    # Panel A: Observation-level pooling grouped by sighting photo count (1, 2, 3, 4+)
    sp_f32 = sp_test_ens.astype(np.float32)
    zero_vec = np.zeros(sp_f32.shape[1], dtype=np.float32)
    obs_rows = []
    for _, grp in test_df.groupby("observation_id", sort=False):
        idxs = grp.index.to_numpy()
        m = len(idxs)
        bucket = (
            "1 Photo"
            if m == 1
            else ("2 Photos" if m == 2 else ("3 Photos" if m == 3 else "4+ Photos"))
        )
        y_bin = int(grp["venomous"].iloc[0])
        y_sp = int(grp["species_idx"].iloc[0])
        raw_c = grp["code"].iloc[0]
        code = str(raw_c).strip().upper() if pd.notna(raw_c) else "UNKNOWN"

        pv = float(np.mean(p_test_vis[idxs]))
        pg = float(np.mean(p_test_geo[idxs]))

        mean_sp = sp_f32[idxs].mean(axis=0)
        pred_sp_v = int(np.argmax(mean_sp))
        pred_sp_g = int(np.argmax(mean_sp + beta * country_log_priors.get(code, zero_vec)))

        obs_rows.append(
            (
                bucket,
                y_bin,
                int(pv >= tau_vis_obs),
                int(pg >= tau_geo_obs),
                int(pred_sp_v == y_sp),
                int(pred_sp_g == y_sp),
            )
        )

    obs_df = pd.DataFrame(
        obs_rows, columns=["bucket", "y", "pv", "pg", "spv", "spg"]
    )
    order = ["1 Photo", "2 Photos", "3 Photos", "4+ Photos"]
    counts, cost_v, cost_g, sp1_v, sp1_g = [], [], [], [], []
    for b in order:
        sub = obs_df[obs_df["bucket"] == b]
        n = len(sub)
        counts.append(n)
        fn_v = int(((sub["y"] == 1) & (sub["pv"] == 0)).sum())
        fp_v = int(((sub["y"] == 0) & (sub["pv"] == 1)).sum())
        fn_g = int(((sub["y"] == 1) & (sub["pg"] == 0)).sum())
        fp_g = int(((sub["y"] == 0) & (sub["pg"] == 1)).sum())
        cost_v.append(1000.0 * (config.FN_COST * fn_v + config.FP_COST * fp_v) / n)
        cost_g.append(1000.0 * (config.FN_COST * fn_g + config.FP_COST * fp_g) / n)
        sp1_v.append(100.0 * sub["spv"].mean())
        sp1_g.append(100.0 * sub["spg"].mean())

    tot_cost_v = float(np.dot(counts, cost_v) / np.sum(counts))
    tot_cost_g = float(np.dot(counts, cost_g) / np.sum(counts))

    fig, (axA, axB) = plt.subplots(
        1, 2, figsize=(16.5, 6.2), gridspec_kw={"wspace": 0.28}
    )

    xx = np.arange(len(order))
    axA.plot(
        xx,
        sp1_v,
        "-o",
        color="#0F766E",
        lw=2.5,
        ms=7.5,
        label="Mode 2 Visual: 1,784-Sp Top-1 (%)",
    )
    axA.plot(
        xx,
        sp1_g,
        "-s",
        color="#B91C1C",
        lw=2.6,
        ms=7.5,
        label="Mode 4 Geo: 1,784-Sp Top-1 (%)",
    )
    for xi, (sv, sg) in enumerate(zip(sp1_v, sp1_g)):
        axA.text(
            xi,
            sv + 1.8,
            f"{sv:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#0F766E",
        )
        axA.text(
            xi,
            sg + 1.8,
            f"{sg:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#B91C1C",
        )
    axA.set_ylim(28, 98)
    axA.set_ylabel("1,784-Species Top-1 Accuracy (%)", fontsize=10.2, fontweight="bold")
    axA.set_xticks(xx)
    axA.set_xticklabels(
        [f"{b}\n(n = {c:,})" for b, c in zip(order, counts)],
        fontsize=9.0,
        fontweight="bold",
    )
    axA.grid(True, linestyle=":", alpha=0.55)

    axA2 = axA.twinx()
    axA2.spines["top"].set_visible(False)
    axA2.spines["right"].set_visible(True)
    axA2.bar(
        xx - 0.16,
        cost_v,
        width=0.28,
        color="#0F766E",
        alpha=0.20,
        edgecolor="#0F766E",
        lw=1.0,
        label="Mode 2 Visual Cost/1k (Bars)",
    )
    axA2.bar(
        xx + 0.16,
        cost_g,
        width=0.28,
        color="#B91C1C",
        alpha=0.20,
        edgecolor="#B91C1C",
        lw=1.0,
        label="Mode 4 Geo Cost/1k (Bars)",
    )
    for xi, (cv, cg) in enumerate(zip(cost_v, cost_g)):
        axA2.text(
            xi - 0.16,
            cv + 4.5,
            f"{cv:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color="#0F766E",
        )
        axA2.text(
            xi + 0.16,
            cg + 4.5,
            f"{cg:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color="#B91C1C",
        )
    axA2.set_ylim(0, 430)
    axA2.set_ylabel(
        "Clinical Cost / 1,000 Sightings (Bars, Lower is Better)",
        fontsize=9.8,
        fontweight="bold",
        color="#475569",
    )
    axA.text(
        0.98,
        0.04,
        f"Weighted Total (n = 7,816, \u03c4*_obs): Visual = {tot_cost_v:.2f} | Geo = {tot_cost_g:.2f}",
        transform=axA.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.7,
        fontweight="bold",
        color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.8),
    )
    axA.set_title(
        "A. Multi-Angle Observation Scaling Across Sightings (n = 7,816)",
        fontsize=11.4,
        fontweight="bold",
        pad=10,
    )
    h1, l1 = axA.get_legend_handles_labels()
    h2, l2 = axA2.get_legend_handles_labels()
    axA.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.7)

    # Panel B: Dual-Head Platt Calibration Mechanism (2.69x -> 3.09x -> 4.64x -> 6.89x -> 18.79x)
    platt_items = [
        ("Exp 5:\nCNX2-Tiny 224", cal_params["models"]["exp5_convnextv2_tiny_dual"]["calibrator"]),
        ("Exp 6a:\nCNX2-Base 224", cal_params["models"]["exp6_convnextv2_base_224"]["calibrator"]),
        ("Exp 6b:\nCNX2-Base 384", cal_params["models"]["exp6_convnextv2_base_384"]["calibrator"]),
        ("Modes 1\u20132:\nVenoScan Base", cal_params["ensemble"]["visual_only"]["calibrator"]),
        ("Modes 3\u20134:\nVenoScan-Geo", cal_params["ensemble"]["country_prior"]["calibrator"]),
    ]
    px = np.arange(len(platt_items))
    w_bins = [float(c["w_bin"]) for _, c in platt_items]
    w_aggs = [float(c["w_agg"]) for _, c in platt_items]
    ratios = [wa / wb for wb, wa in zip(w_bins, w_aggs)]

    axB.bar(
        px - 0.18,
        w_bins,
        width=0.34,
        color="#64748B",
        alpha=0.90,
        label="Binary Toxicity Head Weight (w_bin)",
    )
    axB.bar(
        px + 0.18,
        w_aggs,
        width=0.34,
        color="#6D28D9",
        alpha=0.92,
        label="1,784-Species Aggregate Weight (w_agg)",
    )
    for xi, (wb, wa) in enumerate(zip(w_bins, w_aggs)):
        axB.text(
            xi - 0.18,
            wb + 0.025,
            f"{wb:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color="#475569",
        )
        axB.text(
            xi + 0.18,
            wa + 0.025,
            f"{wa:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color="#6D28D9",
        )
    axB.set_ylim(0, 1.48)
    axB.set_ylabel("Validation-Learned Platt Weight (L-BFGS-B)", fontsize=10.0, fontweight="bold")
    axB.set_xticks(px)
    axB.set_xticklabels([p[0] for p in platt_items], fontsize=8.5, fontweight="bold")
    axB.grid(True, axis="y", linestyle=":", alpha=0.55)

    axB2 = axB.twinx()
    axB2.spines["top"].set_visible(False)
    axB2.spines["right"].set_visible(True)
    axB2.plot(
        px,
        ratios,
        "-D",
        color="#D97706",
        lw=2.5,
        ms=7.2,
        label="Taxonomic Reliance Ratio (w_agg / w_bin)",
        zorder=7,
    )
    for xi, rt in zip(px, ratios):
        if xi <= 1:
            axB2.text(
                xi,
                rt - 0.45,
                f"{rt:.2f}\u00d7",
                ha="center",
                va="top",
                fontsize=8.0,
                fontweight="bold",
                color="#B45309",
                bbox=dict(
                    boxstyle="round,pad=0.16",
                    facecolor="#FFFBEB",
                    edgecolor="#D97706",
                    lw=0.85,
                ),
                zorder=8,
            )
        else:
            axB2.text(
                xi,
                rt + 0.95,
                f"{rt:.2f}\u00d7",
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
                color="#B45309",
                bbox=dict(
                    boxstyle="round,pad=0.16",
                    facecolor="#FFFBEB",
                    edgecolor="#D97706",
                    lw=0.85,
                ),
                zorder=8,
            )
    axB2.set_ylim(0, 23.2)
    axB2.set_ylabel(
        "Taxonomic Reliance Ratio (w_agg / w_bin)",
        fontsize=10.0,
        fontweight="bold",
        color="#B45309",
    )
    axB.set_title(
        "B. Dual-Head Platt Mechanism: Taxonomic Reliance 2.69\u00d7 \u2192 18.79\u00d7",
        fontsize=11.4,
        fontweight="bold",
        pad=10,
    )
    hb1, lb1 = axB.get_legend_handles_labels()
    hb2, lb2 = axB2.get_legend_handles_labels()
    axB.legend(hb1 + hb2, lb1 + lb2, loc="upper left", fontsize=7.8)

    fig.suptitle(
        "Inside VenoScan's Inference Engine: Multi-Angle Observation Scaling & Dual-Head Platt Calibration Mechanism",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    plt.savefig(
        fig_dir / "fig15_multi_angle_and_platt_mechanism.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_bootstrap_and_regional_lift(
    ci_df: pd.DataFrame,
    sig_df: pd.DataFrame,
    test_df: pd.DataFrame,
    y_test: np.ndarray,
    y_sp_test: np.ndarray,
    p_test_vis: np.ndarray,
    tau_vis_img: float,
    t1_vis: np.ndarray,
    p_test_geo: np.ndarray,
    tau_geo_img: float,
    t1_geo: np.ndarray,
    fig_dir: Path,
) -> None:
    fig, (axA, axB) = plt.subplots(
        1,
        2,
        figsize=(16.8, 6.6),
        gridspec_kw={"width_ratios": [1.16, 1.04], "wspace": 0.25},
    )

    # Panel A: 95% Bootstrap CI Forest Plot across all 10 milestones
    name_map = [
        ("Exp 2: ResNet-50 (Baseline)", "Exp 2: ResNet-50 (Baseline)", "#64748B"),
        ("Exp 3: ConvNeXt-V2-Tiny (Raw)", "Exp 3: CNX2-Tiny (Raw)", "#2563EB"),
        ("Exp 4: ConvNeXt-V2-Tiny (YOLO)", "Exp 4: CNX2-Tiny (YOLO)", "#2563EB"),
        ("Exp 5: ConvNeXt-V2-Tiny (Dual-Head)", "Exp 5: CNX2-Tiny (Dual-Head)", "#7B4F9D"),
        ("Exp 7b: EfficientNetV2-M (384+TTA)", "Exp 7b: EffNetV2-M (384+TTA)", "#0F766E"),
        ("Exp 6b: ConvNeXt-V2-Base (384+TTA)", "Exp 6b: CNX2-Base (384+TTA)", "#0F766E"),
        ("VenoScan (Visual, Image)", "Mode 1: VenoScan Base (Single-Photo)", "#10B981"),
        ("VenoScan (Visual, Obs)", "Mode 2: VenoScan + Multi-Angle", "#047857"),
        ("VenoScan-Geo (ER, Image)", "Mode 3: VenoScan-Geo (Single-Photo)", "#EA580C"),
        ("VenoScan-Geo (ER, Obs)", "Mode 4: VenoScan-Geo + Multi-Angle", "#B91C1C"),
    ]
    ci_map = {r["Model"]: r for _, r in ci_df.iterrows()}
    sig_map = {r["Hypothesis"].split(":")[0].strip(): r for _, r in sig_df.iterrows()}

    y = np.arange(len(name_map))
    axA.axhspan(5.5, 9.5, color="#ECFDF5", alpha=0.65, zorder=0)
    for yi, (k, disp, col) in enumerate(name_map):
        pt, lo, hi = _parse_ci_str(ci_map[k]["Cost/1k (95% CI)"])
        axA.errorbar(
            pt,
            yi,
            xerr=[[pt - lo], [hi - pt]],
            fmt="o",
            color=col,
            ecolor=col,
            elinewidth=2.4,
            capsize=4.5,
            markersize=7.2,
            zorder=5,
        )
        p_tag = ""
        if k == "Exp 5: ConvNeXt-V2-Tiny (Dual-Head)" and "H2" in sig_map:
            p_tag = f"  [H2 p={float(sig_map['H2']['p (Cost/1k)']):.4f}]"
        elif k == "Exp 6b: ConvNeXt-V2-Base (384+TTA)" and "H3" in sig_map:
            p_tag = f"  [H3 p={float(sig_map['H3']['p (Cost/1k)']):.4f}]"
        elif k == "VenoScan-Geo (ER, Image)" and "H5" in sig_map:
            p_tag = f"  [H5 p={float(sig_map['H5']['p (Cost/1k)']):.4f}]"
        elif k == "VenoScan-Geo (ER, Obs)" and "H6" in sig_map:
            p_tag = f"  [H6 p={float(sig_map['H6']['p (Cost/1k)']):.4f}]"
        axA.text(
            hi + 8,
            yi,
            f"{pt:.1f} [{lo:.1f}\u2013{hi:.1f}]{p_tag}",
            va="center",
            ha="left",
            fontsize=7.7,
            fontweight="bold",
            color=col,
        )

    axA.set_yticks(y)
    axA.set_yticklabels([d for _, d, _ in name_map], fontsize=8.7, fontweight="bold")
    axA.invert_yaxis()
    axA.set_xlim(45, 725)
    axA.set_xlabel(
        "Clinical Cost / 1,000 Encounters (95% Paired Bootstrap CI, B = 1,000)",
        fontsize=9.8,
        fontweight="bold",
    )
    axA.set_title(
        "A. Clinical Cost/1k 95% Bootstrap CI Forest Plot (10 Milestones)",
        fontsize=11.3,
        fontweight="bold",
        pad=10,
    )
    axA.grid(True, axis="x", linestyle=":", alpha=0.55)

    # Panel B: Global Regional Geolocation Lift across 6 World Regions
    pv = (p_test_vis >= tau_vis_img).astype(int)
    pg = (p_test_geo >= tau_geo_img).astype(int)
    spv_ok = (t1_vis == y_sp_test).astype(int)
    spg_ok = (t1_geo == y_sp_test).astype(int)

    codes = test_df["code"].fillna("UNKNOWN").astype(str).str.strip().str.upper()
    regions = codes.map(lambda c: REGION_MAP.get(c, "Unknown"))

    reg_order = [
        "North America",
        "Latin America",
        "Europe",
        "Africa",
        "Asia",
        "Oceania",
    ]
    r_counts, r_spv, r_spg, r_cv, r_cg = [], [], [], [], []
    for reg in reg_order:
        mask = (regions == reg).to_numpy()
        n = int(mask.sum())
        r_counts.append(n)
        r_spv.append(100.0 * spv_ok[mask].mean())
        r_spg.append(100.0 * spg_ok[mask].mean())
        fn_v = int(((y_test[mask] == 1) & (pv[mask] == 0)).sum())
        fp_v = int(((y_test[mask] == 0) & (pv[mask] == 1)).sum())
        fn_g = int(((y_test[mask] == 1) & (pg[mask] == 0)).sum())
        fp_g = int(((y_test[mask] == 0) & (pg[mask] == 1)).sum())
        r_cv.append(1000.0 * (config.FN_COST * fn_v + config.FP_COST * fp_v) / max(1, n))
        r_cg.append(1000.0 * (config.FN_COST * fn_g + config.FP_COST * fp_g) / max(1, n))

    ry = np.arange(len(reg_order))
    bh = 0.36
    axB.barh(
        ry - bh / 2,
        r_spv,
        height=bh,
        color="#64748B",
        alpha=0.88,
        label="Mode 1: VenoScan Base (Visual)",
    )
    axB.barh(
        ry + bh / 2,
        r_spg,
        height=bh,
        color="#EA580C",
        alpha=0.92,
        label="Mode 3: VenoScan-Geo (+Country)",
    )
    for yi, (sv, sg, cv, cg) in enumerate(zip(r_spv, r_spg, r_cv, r_cg)):
        axB.text(
            sv + 1.0,
            yi - bh / 2,
            f"{sv:.1f}%",
            va="center",
            fontsize=7.9,
            fontweight="bold",
            color="#475569",
        )
        axB.text(
            sg + 1.0,
            yi + bh / 2,
            f"{sg:.1f}%  (+{sg - sv:.1f} pp | Cost {cv:.0f}\u2192{cg:.0f})",
            va="center",
            fontsize=7.9,
            fontweight="bold",
            color="#C2410C",
        )

    axB.set_yticks(ry)
    axB.set_yticklabels(
        [f"{r}\n(n = {c:,})" for r, c in zip(reg_order, r_counts)],
        fontsize=8.8,
        fontweight="bold",
    )
    axB.set_ylim(6.35, -0.55)
    axB.set_xlim(0, 124)
    axB.set_xlabel(
        "1,784-Species Top-1 Accuracy (%) on Blind Test Split",
        fontsize=9.8,
        fontweight="bold",
    )
    axB.set_title(
        "B. Global Regional Geolocation Lift (Mode 1 vs. Mode 3)",
        fontsize=11.3,
        fontweight="bold",
        pad=10,
    )
    axB.grid(True, axis="x", linestyle=":", alpha=0.55)
    axB.legend(loc="lower right", fontsize=8.1)

    fig.suptitle(
        "Statistical Rigor (1,000-Resample Paired Bootstrap Forest Plot) & Global Regional Geolocation Lift",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    plt.savefig(
        fig_dir / "fig16_bootstrap_and_regional_geo_lift.png",
        dpi=300,
        bbox_inches="tight",
    )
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

    if not (fig_dir / "fig7_dataset_eda_histograms.png").exists():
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
        hist_panels.append(
            ("Mode 1: VenoScan Base (Single-Photo)", y_test, p_test_vis, tau_vis_img)
        )

        y_to, p_to, y_sp_to, t1_to, t5_to = compute_obs_level_eval(
            test_df, p_test_vis, sp_test_ens, None, None, 0.0
        )
        hist_panels.append(
            ("Mode 2: VenoScan + Multi-Angle", y_to, p_to, tau_vis_obs)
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
        y_to_g, p_to_g, y_sp_to_g, t1_to_g, t5_to_g = compute_obs_level_eval(
            test_df, p_test_geo, sp_test_ens, test_df["code"], country_log_priors, beta
        )
        hist_panels.append(
            ("Mode 4: VenoScan-Geo + Multi-Angle", y_to_g, p_to_g, tau_geo_obs)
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

        # Build 6-Way Head-to-Head Comparison (Fig 12)
        def pack(short_name, title, y_arr, y_sp_arr, probs, tau, top1):
            preds = (probs >= tau).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_arr, preds, labels=[0, 1]).ravel()
            valid = y_sp_arr >= 0
            return {
                "short_name": short_name,
                "title": title,
                "y_true": y_arr,
                "n": int(len(y_arr)),
                "probs": probs,
                "tau": tau,
                "acc": float(accuracy_score(y_arr, preds)) * 100.0,
                "prec": float(precision_score(y_arr, preds, zero_division=0)) * 100.0,
                "rec": float(recall_score(y_arr, preds, zero_division=0)) * 100.0,
                "f1": float(f1_score(y_arr, preds, zero_division=0)),
                "pr": float(average_precision_score(y_arr, probs)),
                "fn": int(fn),
                "fp": int(fp),
                "cost": 1000.0
                * (config.FN_COST * fn + config.FP_COST * fp)
                / len(y_arr),
                "sp1": float((top1[valid] == y_sp_arr[valid]).mean()) * 100.0,
            }

        p6, tau6, top1_6 = cached_cal[e6]
        p7, tau7, top1_7 = cached_cal[e7]
        head_to_head = [
            pack(
                "EffNetV2-M\n(384px)",
                "Exp 7b: EfficientNetV2-M (384px)",
                y_test,
                y_sp_test,
                p7,
                tau7,
                top1_7,
            ),
            pack(
                "ConvNeXt-V2\nBase (384px)",
                "Exp 6b: ConvNeXt-V2-Base (384px)",
                y_test,
                y_sp_test,
                p6,
                tau6,
                top1_6,
            ),
            pack(
                "Mode 1:\nVenoScan Base",
                "Mode 1: VenoScan Base (Single-Photo)",
                y_test,
                y_sp_test,
                p_test_vis,
                tau_vis_img,
                t1_vis,
            ),
            pack(
                "Mode 2:\n+ Multi-Angle",
                "Mode 2: VenoScan + Multi-Angle (Visual)",
                y_to,
                y_sp_to,
                p_to,
                tau_vis_obs,
                t1_to,
            ),
            pack(
                "Mode 3:\nVenoScan-Geo",
                "Mode 3: VenoScan-Geo (Single-Photo)",
                y_test,
                y_sp_test,
                p_test_geo,
                tau_geo_img,
                t1_geo,
            ),
            pack(
                "Mode 4:\nGeo + Multi",
                "Mode 4: VenoScan-Geo + Multi-Angle (Full ER)",
                y_to_g,
                y_sp_to_g,
                p_to_g,
                tau_geo_obs,
                t1_to_g,
            ),
        ]
        plot_head_to_head_comparison(head_to_head, fig_dir)

    report_df = pd.DataFrame(rows)
    report_df.to_csv(config.RESULTS_DIR / "full_metrics_report.csv", index=False)

    plot_probability_histograms(hist_panels, fig_dir)
    plot_metrics_dashboard(report_df, fig_dir)
    plot_system_architecture(fig_dir)

    if "ensemble" in cal_params:
        ci_df = pd.read_csv(config.RESULTS_DIR / "bootstrap_ci_test.csv")
        sig_df = pd.read_csv(config.RESULTS_DIR / "statistical_significance.csv")
        plot_venoscan_4mode_matrix(report_df, ci_df, fig_dir)
        plot_multi_angle_and_platt(
            test_df,
            cal_params,
            p_test_vis,
            p_test_geo,
            sp_test_ens,
            country_log_priors,
            beta,
            tau_vis_obs,
            tau_geo_obs,
            fig_dir,
        )
        plot_bootstrap_and_regional_lift(
            ci_df,
            sig_df,
            test_df,
            y_test,
            y_sp_test,
            p_test_vis,
            tau_vis_img,
            t1_vis,
            p_test_geo,
            tau_geo_img,
            t1_geo,
            fig_dir,
        )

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
        f"\nUpdated full_metrics_report.csv and Figures 8, 9, 12–16 (300 DPI) in: {fig_dir}"
    )


if __name__ == "__main__":
    main()
