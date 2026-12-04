import config  # Initializes portable paths & local .cache/ first

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)

COLORS = {
    "ink": "#0F172A",
    "navy": "#1B365D",
    "blue": "#1D6FA5",
    "crimson": "#B91C1C",
    "teal": "#0F766E",
    "emerald": "#047857",
    "amber": "#D97706",
    "slate": "#475569",
    "muted": "#64748B",
    "border": "#CBD5E1",
    "bg_slate": "#F8FAFC",
    "bg_blue": "#EFF6FF",
    "bg_crimson": "#FEF2F2",
    "bg_teal": "#F0FDFA",
    "bg_emerald": "#ECFDF5",
    "bg_amber": "#FFFBEB",
}


def _draw_card(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    hdr_col: str,
    bg_col: str,
    hdr_h: float = 0.50,
    title_fs: float = 9.3,
    body_fs: float = 8.0,
    lw: float = 1.7,
    rounding: float = 0.16,
    linespacing: float = 1.32,
) -> None:
    outer = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.04,rounding_size={rounding}",
        facecolor=bg_col,
        edgecolor=hdr_col,
        linewidth=lw,
        zorder=2,
    )
    ax.add_patch(outer)

    hdr = FancyBboxPatch(
        (x, y + h - hdr_h),
        w,
        hdr_h,
        boxstyle=f"round,pad=0.04,rounding_size={rounding}",
        facecolor=hdr_col,
        edgecolor=hdr_col,
        linewidth=1.0,
        zorder=3,
    )
    ax.add_patch(hdr)

    ax.text(
        x + w / 2.0,
        y + h - hdr_h / 2.0,
        title,
        ha="center",
        va="center",
        color="white",
        fontsize=title_fs,
        fontweight="bold",
        zorder=4,
    )
    if body:
        ax.text(
            x + w / 2.0,
            y + (h - hdr_h) / 2.0,
            body,
            ha="center",
            va="center",
            color=COLORS["ink"],
            fontsize=body_fs,
            linespacing=linespacing,
            zorder=4,
        )


def _draw_arrow(
    ax,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = "#334155",
    lw: float = 1.8,
    ls: str = "-",
    rad: float = 0.0,
    scale: float = 14.0,
) -> None:
    conn = f"arc3,rad={rad}" if abs(rad) > 1e-6 else "arc3,rad=0.0"
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=scale,
            color=color,
            linewidth=lw,
            linestyle=ls,
            connectionstyle=conn,
            zorder=5,
        )
    )


def generate_meth_fig1(fig_dir: Path) -> Path:
    """Centerpiece 5-Stage End-to-End VenoScan & VenoScan-Geo System Architecture Artwork."""
    fig, ax = plt.subplots(figsize=(18.8, 9.2))
    ax.set_xlim(0, 18.8)
    ax.set_ylim(0, 9.2)
    ax.axis("off")

    ax.text(
        9.4,
        8.86,
        "VenoScan & VenoScan-Geo: End-to-End Pure-CNN Clinical Snakebite Triage Architecture",
        ha="center",
        va="center",
        fontsize=14.8,
        fontweight="bold",
        color=COLORS["ink"],
    )
    ax.text(
        9.4,
        8.48,
        "Object-Localized 80/20 Pure-CNN Ensemble, Validation-Frozen Platt & 209-Country Bayesian Priors, Dual-Space Pooling, and Sink-Free LayerCAM",
        ha="center",
        va="center",
        fontsize=9.8,
        color=COLORS["slate"],
    )

    # Stage 1: Field Input
    _draw_card(
        ax,
        0.30,
        3.55,
        2.55,
        3.05,
        "Stage 1: Field Input",
        "1 Photo (Single-Photo)\n"
        "or 2\u20136 Angles (Multi-Angle)\n"
        "EXIF-Transposed RGB\n\n"
        "Optional Clinical Context:\n"
        "ISO 3166-1 alpha-2 Code c\n"
        "(209 Supported Countries)",
        COLORS["slate"],
        COLORS["bg_slate"],
        hdr_h=0.50,
        title_fs=9.3,
        body_fs=8.0,
    )

    # Stage 2: Localization & Safety Gate
    _draw_card(
        ax,
        3.30,
        3.35,
        3.10,
        3.45,
        "Stage 2: Localization & Gate",
        "YOLOv8m-oiv7 @ 512px RGB\n"
        "(Exact PIL RGB Parity)\n"
        "\u2022 Snake conf \u2265 0.20 (51.08%):\n"
        "  +15% Margin Crop (58.0% BG Cut)\n"
        "\u2022 Camouflaged Fallback (48.92%):\n"
        "  Full Frame Retained Safely\n"
        "\u2022 2-Tier Non-Snake Safety Gate:\n"
        "  conf \u2265 0.65 & 0 hints \u2265 0.08",
        COLORS["blue"],
        COLORS["bg_blue"],
        hdr_h=0.50,
        title_fs=9.3,
        body_fs=7.9,
    )

    # Stage 3a: Hero Pure-CNN (80%)
    _draw_card(
        ax,
        6.88,
        5.05,
        3.35,
        1.90,
        "Stage 3a: Hero Pure-CNN (80%)",
        "ConvNeXt-V2-Base (88.7M, FCMAE)\n"
        "384\u00d7384 + 4-View GPU TTA\n"
        "GAP \u2295 Safe-GeM \u2192 LayerNorm (2,048-d)\n"
        "Dual Heads: z_sp [1,784] & z_bin [1]",
        COLORS["crimson"],
        COLORS["bg_crimson"],
        hdr_h=0.46,
        title_fs=9.1,
        body_fs=7.85,
    )

    # Stage 3b: Partner Pure-CNN (20%)
    _draw_card(
        ax,
        6.88,
        2.85,
        3.35,
        1.90,
        "Stage 3b: Partner Pure-CNN (20%)",
        "EfficientNetV2-M (54.1M, IN-21k)\n"
        "384\u00d7384 + 4-View GPU TTA\n"
        "GAP \u2295 Safe-GeM \u2192 LayerNorm (2,560-d)\n"
        "Dual Heads: z_sp [1,784] & z_bin [1]",
        COLORS["teal"],
        COLORS["bg_teal"],
        hdr_h=0.46,
        title_fs=9.1,
        body_fs=7.85,
    )

    # Stage 4: Calibration, Geo Prior & Multi-Angle Core
    _draw_card(
        ax,
        10.72,
        3.82,
        3.58,
        3.13,
        "Stage 4: Calibration & Pooling",
        "80/20 Logit Ensemble Fusion\n"
        "3-Param Dual-Head Platt Scaling\n"
        "(ECE = 0.0051 | Brier = 0.0226)\n"
        "\u2022 Dual-Space Multi-Angle (M \u2265 2):\n"
        "  Prob-Mean Risk & Logit-Mean Sp\n"
        "\u2022 Asymmetric Cost (5\u00b7FN + 2\u00b7FP):\n"
        "  \u03c4* \u2248 0.285 (\u03c4_Bayes = 2/7 = 0.2857)",
        COLORS["navy"],
        COLORS["bg_slate"],
        hdr_h=0.50,
        title_fs=9.2,
        body_fs=7.85,
    )

    # Optional VenoScan-Geo Prior Box
    _draw_card(
        ax,
        10.72,
        1.98,
        3.58,
        1.42,
        "Optional: VenoScan-Geo Prior",
        "209-Country Bayesian Log-Prior\n"
        "z_sp + 0.75 \u00b7 log P(c | s), \u03b1 = 2.0\n"
        "(Fit Strictly on Train Split)",
        COLORS["amber"],
        COLORS["bg_amber"],
        hdr_h=0.42,
        title_fs=8.9,
        body_fs=7.75,
    )

    # Stage 5: Clinical Output & Explainability
    _draw_card(
        ax,
        14.78,
        3.35,
        3.70,
        3.60,
        "Stage 5: Clinical Output & XAI",
        "Calibrated Venomous Risk (%)\n"
        "Binary Verdict: VENOMOUS / HARMLESS\n"
        "Top-5 Species Posterior (1,784 Taxa)\n"
        "3-Tier Clinical KB (species_kb.py)\n"
        "Signed Dual-Backbone LayerCAM\n"
        "Thread-Safe 2-Row PNG Triage Card\n"
        "(340.2 MB fp16 | ~379 ms RTX 5070)",
        COLORS["emerald"],
        COLORS["bg_emerald"],
        hdr_h=0.50,
        title_fs=9.3,
        body_fs=7.9,
    )

    # Overhead non-crossing Signed Dual-Backbone LayerCAM Arc
    ax.plot(
        [10.28, 10.45, 10.45],
        [3.80, 3.80, 7.12],
        color=COLORS["emerald"],
        lw=1.4,
        ls=":",
        zorder=4,
    )
    ax.plot(
        [8.55, 10.45],
        [7.12, 7.12],
        color=COLORS["emerald"],
        lw=1.4,
        ls=":",
        zorder=4,
    )
    ax.plot([8.55, 8.55], [7.00, 7.12], color=COLORS["emerald"], lw=1.4, ls=":", zorder=4)
    _draw_arrow(
        ax,
        8.55,
        7.12,
        16.63,
        7.02,
        color=COLORS["emerald"],
        lw=1.9,
        ls="--",
        rad=-0.11,
    )
    ax.text(
        12.60,
        7.82,
        "Signed Dual-Backbone LayerCAM: 0.65 \u00b7 ConvNeXt-V2 Stage-3 (24\u00d724) + 0.35 \u00b7 EffNetV2-M bn2 (12\u00d712)",
        ha="center",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color=COLORS["emerald"],
        bbox=dict(
            boxstyle="round,pad=0.24",
            facecolor=COLORS["bg_emerald"],
            edgecolor=COLORS["emerald"],
            lw=1.0,
        ),
        zorder=6,
    )

    # Pipeline Arrows
    _draw_arrow(ax, 2.91, 5.08, 3.24, 5.08, COLORS["slate"])
    _draw_arrow(ax, 6.46, 5.42, 6.82, 5.95, COLORS["crimson"])
    _draw_arrow(ax, 6.46, 4.72, 6.82, 3.85, COLORS["teal"])
    _draw_arrow(ax, 10.29, 5.95, 10.66, 5.55, COLORS["crimson"])
    _draw_arrow(ax, 10.29, 3.85, 10.66, 4.85, COLORS["teal"])
    _draw_arrow(ax, 12.51, 3.46, 12.51, 3.76, COLORS["amber"], ls="--")
    _draw_arrow(ax, 14.36, 5.15, 14.72, 5.15, COLORS["emerald"])

    # Bottom 4-Mode Verified Metrics Strip
    banner = FancyBboxPatch(
        (0.30, 0.20),
        18.18,
        1.42,
        boxstyle="round,pad=0.04,rounding_size=0.16",
        facecolor=COLORS["bg_slate"],
        edgecolor=COLORS["border"],
        linewidth=1.4,
        zorder=2,
    )
    ax.add_patch(banner)
    ax.text(
        9.39,
        1.36,
        "4 Verified VenoScan Deployment Modes on Official Held-Out SnakeCLEF 2023 Blind Test Split (14,117 Photos / 7,816 Sightings)",
        ha="center",
        va="center",
        fontsize=9.7,
        fontweight="bold",
        color=COLORS["ink"],
        zorder=3,
    )

    mode_specs = [
        (
            "Mode 1: VenoScan Base (Single-Photo, Visual)",
            "93.92% Acc | 90.21% Rec | 58.5% SpTop-1 | Cost 175.7",
            "#0F766E",
        ),
        (
            "Mode 2: VenoScan + Multi-Angle (Visual)",
            "94.88% Acc | 92.42% Rec | 64.4% SpTop-1 | Cost 146.5",
            COLORS["emerald"],
        ),
        (
            "Mode 3: VenoScan-Geo (Single-Photo + Country)",
            "95.63% Acc | 92.91% Rec | 71.6% SpTop-1 | Cost 126.5",
            COLORS["amber"],
        ),
        (
            "Mode 4: VenoScan-Geo + Multi-Angle (Full ER)",
            "96.55% Acc | 94.86% Rec | 76.4% SpTop-1 | Cost 99.0",
            COLORS["crimson"],
        ),
    ]
    for i, (m_title, m_stats, m_col) in enumerate(mode_specs):
        mx = 0.48 + i * 4.48
        m_card = FancyBboxPatch(
            (mx, 0.34),
            4.32,
            0.78,
            boxstyle="round,pad=0.03,rounding_size=0.11",
            facecolor="white",
            edgecolor=m_col,
            linewidth=1.5,
            zorder=3,
        )
        ax.add_patch(m_card)
        ax.text(
            mx + 2.16,
            0.90,
            m_title,
            ha="center",
            va="center",
            fontsize=7.65,
            fontweight="bold",
            color=m_col,
            zorder=4,
        )
        ax.text(
            mx + 2.16,
            0.54,
            m_stats,
            ha="center",
            va="center",
            fontsize=7.45,
            fontweight="bold",
            color=COLORS["ink"],
            zorder=4,
        )

    out_path = fig_dir / "meth_fig1_end_to_end_architecture.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    return out_path


def generate_meth_fig2(fig_dir: Path) -> Path:
    """Dual-Head Pure-CNN Topology, GAP + Safe-GeM & ClinicalDualHeadLoss Schematic."""
    fig, ax = plt.subplots(figsize=(19.2, 9.8))
    ax.set_xlim(0, 19.2)
    ax.set_ylim(0, 9.8)
    ax.axis("off")

    ax.text(
        9.6,
        9.44,
        "Dual-Head Pure-CNN Topology, GAP \u2295 Safe-GeM Pooling & ClinicalDualHeadLoss Signal Flow",
        ha="center",
        va="center",
        fontsize=14.8,
        fontweight="bold",
        color=COLORS["ink"],
    )
    ax.text(
        9.6,
        9.06,
        "Exact Tensor Shapes (model.py), Float32-Guarded Pooling & Multi-Task Loss Formulation with Zero Venomous-to-Harmless Label-Smoothing Leakage",
        ha="center",
        va="center",
        fontsize=9.6,
        color=COLORS["slate"],
    )

    # Column 1: Input Tensor
    _draw_card(
        ax,
        0.30,
        3.85,
        2.30,
        2.95,
        "1. Input Tensor",
        "Localized RGB Crop\n"
        "x \u2208 R^[B, 3, 384, 384]\n\n"
        "Channel Norm:\n"
        "\u2022 CNX2: ImageNet\n"
        "  (0.485, 0.456, 0.406)\n"
        "\u2022 EffV2-M: Symmetric\n"
        "  (0.500, 0.500, 0.500)",
        COLORS["slate"],
        COLORS["bg_slate"],
        hdr_h=0.48,
        title_fs=9.1,
        body_fs=7.75,
    )

    # Column 2: Pure-CNN Backbones
    _draw_card(
        ax,
        3.05,
        5.55,
        3.40,
        2.65,
        "2a. ConvNeXt-V2-Base (80%)",
        "7\u00d77 Depthwise Conv + GRN\n"
        "drop_path = 0.20 | bf16 AMP\n"
        "\u2022 Stage 3: [B, 512, 24, 24]\n"
        "  (Tapped for Sink-Free LayerCAM)\n"
        "\u2022 Stage 4 Output:\n"
        "  F \u2208 R^[B, 1024, 12, 12]",
        COLORS["crimson"],
        COLORS["bg_crimson"],
        hdr_h=0.48,
        title_fs=9.0,
        body_fs=7.8,
    )
    _draw_card(
        ax,
        3.05,
        2.35,
        3.40,
        2.65,
        "2b. EfficientNetV2-M (20%)",
        "Fused-MBConv + MBConv\n"
        "drop_path = 0.20 | bf16 AMP\n"
        "\u2022 Stage 7 / bn2 Output:\n"
        "  F \u2208 R^[B, 1280, 12, 12]\n"
        "  (Tapped for Partner LayerCAM)\n"
        "\u2022 [Exp 5 Tiny: 768 \u00d7 7 \u00d7 7]",
        COLORS["teal"],
        COLORS["bg_teal"],
        hdr_h=0.48,
        title_fs=9.0,
        body_fs=7.8,
    )

    # Column 3: Parallel GAP + Safe-GeM & Concatenation
    _draw_card(
        ax,
        6.92,
        6.45,
        3.35,
        1.75,
        "3a. Global Avg Pool (GAP)",
        "F.adaptive_avg_pool2d(F, 1)\n"
        "g_GAP \u2208 R^[B, C]\n"
        "Captures Whole-Body Context",
        COLORS["blue"],
        COLORS["bg_blue"],
        hdr_h=0.44,
        title_fs=8.9,
        body_fs=7.85,
    )
    _draw_card(
        ax,
        6.92,
        4.05,
        3.35,
        2.05,
        "3b. Safe-GeM (Forced fp32)",
        "ReLU(F) \u2192 clamp(\u03b5 = 1e-6)\n"
        "(1/H'W' \u2211 x^p)^(1/p), p_0 = 3.0\n"
        "Learnable p \u2208 [1.0, 6.0] \u2192 R^[B, C]\n"
        "Spotlights Cranial & Fang Cues",
        COLORS["navy"],
        COLORS["bg_slate"],
        hdr_h=0.44,
        title_fs=8.9,
        body_fs=7.8,
    )
    _draw_card(
        ax,
        6.92,
        2.15,
        3.35,
        1.50,
        "3c. Concat + LayerNorm",
        "h = LayerNorm([g_GAP \u2295 g_GeM])\n"
        "h \u2208 R^[B, 2C]\n"
        "(2,048-d Base | 2,560-d EffV2-M)",
        COLORS["slate"],
        COLORS["bg_slate"],
        hdr_h=0.42,
        title_fs=8.9,
        body_fs=7.8,
    )

    # Column 4: Dual Prediction Heads
    _draw_card(
        ax,
        10.75,
        5.55,
        3.35,
        2.65,
        "4a. 1,784-Species Head",
        "Dropout(p = 0.20)\n"
        "\u2192 Linear(2C \u2192 1,784)\n"
        "z_sp \u2208 R^[B, 1784]\n\n"
        "Implied Venomous Mass:\n"
        "p_agg = \u2211_{k \u2208 V} softmax(z_sp)_k\n"
        "(|V| = 285 MIVS | 1,499 Harmless)",
        COLORS["teal"],
        COLORS["bg_teal"],
        hdr_h=0.46,
        title_fs=9.0,
        body_fs=7.75,
    )
    _draw_card(
        ax,
        10.75,
        2.15,
        3.35,
        2.55,
        "4b. Binary Toxicity Head",
        "Linear(2C \u2192 512)\n"
        "\u2192 SiLU(inplace=True)\n"
        "\u2192 Dropout(p = 0.30)\n"
        "\u2192 Linear(512 \u2192 1)\n"
        "z_bin \u2208 R^[B]",
        COLORS["crimson"],
        COLORS["bg_crimson"],
        hdr_h=0.46,
        title_fs=9.0,
        body_fs=7.85,
    )

    # Column 5: ClinicalDualHeadLoss (Forced fp32)
    _draw_card(
        ax,
        14.92,
        6.35,
        3.98,
        2.15,
        "5a. Cost-Sensitive Species CE (0.6\u00b7L_sp)",
        "Label Smoothing \u03b5 = 0.10 via Affinity A(y, k):\n"
        "\u2022 If y \u2208 V: A = 0.6\u00b71[k \u2208 V], k \u2260 y\n"
        "  (Exact 0.0 Venomous \u2192 Harmless Leakage!)\n"
        "\u2022 If y \u2209 V: 0.8 (Harmless) / 0.6 (Venomous)",
        COLORS["teal"],
        COLORS["bg_teal"],
        hdr_h=0.45,
        title_fs=8.85,
        body_fs=7.7,
    )
    _draw_card(
        ax,
        14.92,
        3.95,
        3.98,
        1.95,
        "5b. Cross-Head Consistency (0.2\u00b7L_cons)",
        "L_cons = BCEWithLogits(z_bin, sg(p_agg))\n"
        "p_agg clamped to [1e-6, 1 \u2212 1e-6]\n"
        "Stop-Gradient (.detach()) Distills Taxonomic\n"
        "Knowledge into z_bin Without Corrupting z_sp",
        COLORS["amber"],
        COLORS["bg_amber"],
        hdr_h=0.45,
        title_fs=8.85,
        body_fs=7.7,
    )
    _draw_card(
        ax,
        14.92,
        1.65,
        3.98,
        1.90,
        "5c. Asymmetric Focal BCE (1.0\u00b7L_bin)",
        "L_bin = w(y) \u00b7 (1 \u2212 p_t)^\u03b3 \u00b7 BCE(z_bin, y)\n"
        "\u03b1_+ = C_FN / C_FP = 5 / 2 = 2.5 (if y = 1)\n"
        "w(0) = 1.0 | Focal \u03b3 = 2.0 (Hard-Example Focus)",
        COLORS["crimson"],
        COLORS["bg_crimson"],
        hdr_h=0.45,
        title_fs=8.85,
        body_fs=7.75,
    )

    # Arrows across columns
    _draw_arrow(ax, 2.65, 5.65, 2.99, 6.65, COLORS["crimson"])
    _draw_arrow(ax, 2.65, 4.95, 2.99, 3.75, COLORS["teal"])

    _draw_arrow(ax, 6.51, 7.15, 6.86, 7.25, COLORS["blue"])
    _draw_arrow(ax, 6.51, 6.45, 6.86, 5.25, COLORS["navy"])
    _draw_arrow(ax, 6.51, 4.10, 6.86, 7.00, COLORS["blue"], rad=-0.08)
    _draw_arrow(ax, 6.51, 3.65, 6.86, 4.85, COLORS["navy"])

    # GAP & Safe-GeM down into Concat + LayerNorm (routed cleanly along right edge of Col 3)
    ax.plot([10.32, 10.48, 10.48], [7.25, 7.25, 3.05], color=COLORS["slate"], lw=1.6, zorder=4)
    ax.plot([10.32, 10.48], [4.95, 4.95], color=COLORS["slate"], lw=1.6, zorder=4)
    _draw_arrow(ax, 10.48, 3.05, 10.31, 2.90, COLORS["slate"], lw=1.6)

    # Concat + LayerNorm to Species Head and Toxicity Head
    _draw_arrow(ax, 10.33, 3.15, 10.70, 6.55, COLORS["teal"], rad=-0.10)
    _draw_arrow(ax, 10.33, 2.75, 10.70, 3.25, COLORS["crimson"])

    # Heads to Losses
    _draw_arrow(ax, 14.16, 7.35, 14.86, 7.35, COLORS["teal"])
    # Stop-gradient bridge from p_agg to L_cons
    _draw_arrow(ax, 14.16, 6.05, 14.86, 5.00, COLORS["amber"], lw=2.0, ls="--")
    ax.text(
        14.51,
        5.18,
        "sg(p_agg)",
        ha="center",
        va="center",
        fontsize=7.5,
        fontweight="bold",
        color=COLORS["amber"],
        bbox=dict(
            boxstyle="round,pad=0.14",
            facecolor="white",
            edgecolor=COLORS["amber"],
            lw=0.9,
        ),
        zorder=7,
    )
    # z_bin to L_cons and L_bin
    _draw_arrow(ax, 14.16, 3.75, 14.86, 4.65, COLORS["crimson"])
    _draw_arrow(ax, 14.16, 3.00, 14.86, 2.65, COLORS["crimson"])

    # Bottom Total Objective Strip
    tot_box = FancyBboxPatch(
        (0.30, 0.25),
        18.58,
        0.98,
        boxstyle="round,pad=0.04,rounding_size=0.15",
        facecolor=COLORS["bg_emerald"],
        edgecolor=COLORS["emerald"],
        linewidth=1.6,
        zorder=2,
    )
    ax.add_patch(tot_box)
    ax.text(
        9.59,
        0.74,
        "Forced Float32 Multi-Task Objective:   L_total = L_bin + 0.6 \u00b7 L_sp + 0.2 \u00b7 L_cons     "
        "|     Controlled Ablation Gain (H2, Exp 5 vs. Exp 4): +0.0797 PR-AUC & \u2212104.34 Cost/1k (p = 0.0020)",
        ha="center",
        va="center",
        fontsize=9.3,
        fontweight="bold",
        color=COLORS["emerald"],
        zorder=3,
    )

    out_path = fig_dir / "meth_fig2_dual_head_topology_and_loss.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    return out_path


def generate_meth_fig3(fig_dir: Path) -> Path:
    """3-Stage Progressive Training Curriculum & 4-Mode Clinical Serving / Dual-Space Pooling Flow."""
    fig, ax = plt.subplots(figsize=(19.2, 10.4))
    ax.set_xlim(0, 19.2)
    ax.set_ylim(0, 10.4)
    ax.axis("off")

    ax.text(
        9.6,
        10.05,
        "VenoScan Three-Stage Progressive Training Curriculum & 4-Mode Clinical Serving Protocol",
        ha="center",
        va="center",
        fontsize=14.8,
        fontweight="bold",
        color=COLORS["ink"],
    )
    ax.text(
        9.6,
        9.68,
        "Strict Observation-Grouped Validation Protocol (Zero Test Leakage) Paired with Dual-Space Multi-Angle Clinical Triage",
        ha="center",
        va="center",
        fontsize=9.7,
        color=COLORS["slate"],
    )

    # ==================== TOP ROW: TRAINING & VALIDATION-ONLY CALIBRATION ====================
    ax.text(
        0.32,
        9.22,
        "A. Offline Progressive Training, Validation-Only Calibration & 4.0\u00d7 fp16 Weight Compression Pipeline",
        ha="left",
        va="center",
        fontsize=11.0,
        fontweight="bold",
        color=COLORS["navy"],
    )

    train_steps = [
        (
            "1. Audit & Group Split",
            "prepare_data.py\n"
            "\u2022 168,262 RGB JPEGs\n"
            "  (156 missing, 0 corrupt)\n"
            "\u2022 StratifiedGroupKFold(7)\n"
            "  by observation_id\n"
            "\u2022 0 Overlap | 0 Unseen Sp",
            COLORS["slate"],
            COLORS["bg_slate"],
        ),
        (
            "2. Offline Box Cache",
            "detect_boxes.py\n"
            "\u2022 YOLOv8m-oiv7 @ 512px\n"
            "  across 168,257 paths\n"
            "\u2022 crop_boxes.csv (13.8 MB)\n"
            "\u2022 51.08% Detected (\u22650.20)\n"
            "\u2022 58.0% Mean BG Removed",
            COLORS["blue"],
            COLORS["bg_blue"],
        ),
        (
            "3. Stage-1 Warmup",
            "train.py (1\u20132 Epochs)\n"
            "\u2022 Freeze backbone (.eval())\n"
            "  backbone_lr = 0.0\n"
            "\u2022 Align 1,784-Sp & Bin\n"
            "  heads at head_lr\n"
            "\u2022 Unfreeze & ema.set()",
            COLORS["amber"],
            COLORS["bg_amber"],
        ),
        (
            "4. Stage-2 224\u00d7224",
            "train.py (12\u201316 Epochs)\n"
            "\u2022 LLRD = 0.85 AdamW\n"
            "\u2022 Cosine LR (5% warmup)\n"
            "\u2022 ModelEmaV3 (0.9992)\n"
            "\u2022 20\u00d7 Inv-\u221aN_s Sampler\n"
            "\u2022 Crop Jitter U(0.05, 0.25)",
            COLORS["teal"],
            COLORS["bg_teal"],
        ),
        (
            "5. Stage-3 384\u00d7384",
            "train.py (4-Ep Polish)\n"
            "\u2022 Init Stage-2 EMA best.pt\n"
            "\u2022 grad_ckpt + light_aug\n"
            "\u2022 bf16 AMP + fp32 Loss\n"
            "\u2022 Base Ep 2: 0.9257 PR\n"
            "\u2022 EffV2 Ep 1: 0.8882 PR",
            COLORS["crimson"],
            COLORS["bg_crimson"],
        ),
        (
            "6. Val Freeze & Export",
            "evaluate.py + export\n"
            "\u2022 Val (22,021): 80/20 w,\n"
            "  3-Param Platt (L-BFGS-B),\n"
            "  \u03b2=0.75 Prior & \u03c4*\n"
            "\u2022 EMA fp32 \u2192 fp16 (4.0\u00d7)\n"
            "\u2022 340.2 MB Release Bundle",
            COLORS["emerald"],
            COLORS["bg_emerald"],
        ),
    ]

    tw, tg, tx0, ty0, th = 2.84, 0.28, 0.30, 6.05, 2.92
    for i, (st_title, st_body, hc, bc) in enumerate(train_steps):
        sx = tx0 + i * (tw + tg)
        _draw_card(
            ax,
            sx,
            ty0,
            tw,
            th,
            st_title,
            st_body,
            hc,
            bc,
            hdr_h=0.46,
            title_fs=8.85,
            body_fs=7.65,
            linespacing=1.30,
        )
        if i < len(train_steps) - 1:
            _draw_arrow(
                ax,
                sx + tw + 0.05,
                ty0 + th / 2.0,
                sx + tw + tg - 0.05,
                ty0 + th / 2.0,
                color=COLORS["slate"],
                lw=1.7,
            )

    # Divider Line
    ax.plot([0.25, 18.95], [5.58, 5.58], color=COLORS["border"], lw=1.5, ls="--")

    # ==================== BOTTOM ROW: 4-MODE SERVING & DUAL-SPACE POOLING ====================
    ax.text(
        0.32,
        5.20,
        "B. Live 4-Mode Clinical Serving Decision Tree & Dual-Space Multi-Angle Pooling (predict.py)",
        ha="left",
        va="center",
        fontsize=11.0,
        fontweight="bold",
        color=COLORS["navy"],
    )

    # Col 1: Encounter Input & Per-Angle Ensemble Forward
    _draw_card(
        ax,
        0.30,
        1.15,
        3.40,
        3.72,
        "1. Encounter & Per-Photo Forward",
        "Encounter E_i: M \u2208 {1..6} Angles\n"
        "+ Optional Country c_i \u2208 C_209 \u222a {\u2205}\n\n"
        "Per Photo m = 1..M:\n"
        "\u2022 YOLOv8m-oiv7 (+15% Crop / Gate)\n"
        "\u2022 4-View TTA (CUDA/MPS) or\n"
        "  Fast 1-View (CPU Laptop)\n"
        "\u2022 80/20 Logit Fusion:\n"
        "  z_bin^(m) = 0.8 z_6 + 0.2 z_7\n"
        "  z_sp^(m)  = 0.8 s_6 + 0.2 s_7",
        COLORS["slate"],
        COLORS["bg_slate"],
        hdr_h=0.46,
        title_fs=8.85,
        body_fs=7.65,
    )

    # Col 2: Geographic Branch (Visual vs Country Prior)
    _draw_card(
        ax,
        4.18,
        3.12,
        3.95,
        1.75,
        "2a. Visual-Only Path (c_i = \u2205)",
        "s_adj^(m) = z_sp^(m)  (\u03b2 = 0.0)\n"
        "p_agg^(m) = \u2211_{k \u2208 V} softmax(s_adj^(m))_k\n"
        "Visual Platt: w_bin=0.159, w_agg=1.095\n"
        "b = \u22120.262  (Reliance Ratio = 6.89\u00d7)",
        COLORS["teal"],
        COLORS["bg_teal"],
        hdr_h=0.43,
        title_fs=8.75,
        body_fs=7.6,
    )
    _draw_card(
        ax,
        4.18,
        1.15,
        3.95,
        1.75,
        "2b. VenoScan-Geo Path (c_i \u2208 C_209)",
        "s_adj^(m) = z_sp^(m) + 0.75 \u00b7 log P(c_i | s)\n"
        "p_agg^(m) = \u2211_{k \u2208 V} softmax(s_adj^(m))_k\n"
        "Geo Platt: w_bin=0.058, w_agg=1.098\n"
        "b = \u22120.330  (Reliance Ratio = 18.79\u00d7)",
        COLORS["amber"],
        COLORS["bg_amber"],
        hdr_h=0.43,
        title_fs=8.75,
        body_fs=7.6,
    )

    # Col 3: Dual-Space Multi-Angle Pooling
    _draw_card(
        ax,
        8.62,
        3.12,
        4.10,
        1.75,
        "3a. Risk Pooling (Probability Space)",
        "p_final = (1 / M) \u2211_{m=1}^M p_cal^(m)\n"
        "\u2022 Bounded [0, 1]: prevents 1 blurry\n"
        "  extreme logit from swamping M\u22121 views\n"
        "\u2022 Verdict: VENOMOUS iff p_final \u2265 \u03c4*",
        COLORS["navy"],
        COLORS["bg_blue"],
        hdr_h=0.43,
        title_fs=8.75,
        body_fs=7.6,
    )
    _draw_card(
        ax,
        8.62,
        1.15,
        4.10,
        1.75,
        "3b. Species Pooling (Logit Space)",
        "z_sp^obs = (1 / M) \u2211_{m=1}^M s_adj^(m)\n"
        "\u2022 Geometric mean of class likelihoods\n"
        "\u2022 Country prior added consistently\n"
        "\u2022 Top-5 Species = argsort(softmax(z_sp^obs))",
        COLORS["blue"],
        COLORS["bg_slate"],
        hdr_h=0.43,
        title_fs=8.75,
        body_fs=7.6,
    )

    # Col 4: 4 Deployment Modes Output Stack
    mode_rows = [
        (
            "Mode 1: VenoScan Base",
            "M = 1 | Visual | \u03c4* = 0.255  \u2192  93.92% Acc | 90.21% Rec | Cost 175.67",
            "#0F766E",
            COLORS["bg_teal"],
        ),
        (
            "Mode 2: VenoScan + Multi-Angle",
            "M \u2265 2 | Visual | \u03c4* = 0.280  \u2192  94.88% Acc | 92.42% Rec | Cost 146.49",
            COLORS["emerald"],
            COLORS["bg_emerald"],
        ),
        (
            "Mode 3: VenoScan-Geo (Single)",
            "M = 1 | +Country | \u03c4* = 0.280  \u2192  95.63% Acc | 92.91% Rec | Cost 126.51",
            COLORS["amber"],
            COLORS["bg_amber"],
        ),
        (
            "Mode 4: VenoScan-Geo + Multi-Angle",
            "M \u2265 2 | +Country | \u03c4* = 0.290  \u2192  96.55% Acc | 94.86% Rec | Cost 99.03",
            COLORS["crimson"],
            COLORS["bg_crimson"],
        ),
    ]
    for idx, (mt, mb, mc, mbg) in enumerate(mode_rows):
        my = 4.02 - idx * 0.96
        card = FancyBboxPatch(
            (13.20, my),
            5.68,
            0.84,
            boxstyle="round,pad=0.03,rounding_size=0.11",
            facecolor=mbg,
            edgecolor=mc,
            linewidth=1.5,
            zorder=3,
        )
        ax.add_patch(card)
        ax.text(
            16.04,
            my + 0.58,
            mt,
            ha="center",
            va="center",
            fontsize=8.3,
            fontweight="bold",
            color=mc,
            zorder=4,
        )
        ax.text(
            16.04,
            my + 0.24,
            mb,
            ha="center",
            va="center",
            fontsize=7.55,
            fontweight="bold",
            color=COLORS["ink"],
            zorder=4,
        )

    # Bottom Explainability Strip
    xai_bar = FancyBboxPatch(
        (0.30, 0.22),
        18.58,
        0.66,
        boxstyle="round,pad=0.03,rounding_size=0.12",
        facecolor=COLORS["bg_emerald"],
        edgecolor=COLORS["emerald"],
        linewidth=1.4,
        zorder=2,
    )
    ax.add_patch(xai_bar)
    ax.text(
        9.59,
        0.55,
        "Verdict-Signed Explainability:  s = +1 (VENOMOUS) or s = \u22121 (HARMLESS)  \u2192  "
        "LayerCAM(0.65\u00b7CNX2_Stage3 + 0.35\u00b7EffV2_bn2) with Zero-Leak finally{} Hook Cleanup",
        ha="center",
        va="center",
        fontsize=8.5,
        fontweight="bold",
        color=COLORS["emerald"],
        zorder=3,
    )

    # Arrows in Bottom Section
    _draw_arrow(ax, 3.76, 3.55, 4.12, 3.95, COLORS["teal"])
    _draw_arrow(ax, 3.76, 2.45, 4.12, 2.05, COLORS["amber"])

    _draw_arrow(ax, 8.19, 4.00, 8.56, 4.00, COLORS["navy"])
    _draw_arrow(ax, 8.19, 3.70, 8.56, 2.25, COLORS["blue"])
    _draw_arrow(ax, 8.19, 2.25, 8.56, 3.70, COLORS["navy"])
    _draw_arrow(ax, 8.19, 1.95, 8.56, 1.95, COLORS["blue"])

    _draw_arrow(ax, 12.78, 4.15, 13.14, 4.44, "#0F766E")
    _draw_arrow(ax, 12.78, 3.80, 13.14, 3.48, COLORS["emerald"])
    _draw_arrow(ax, 12.78, 2.25, 13.14, 2.52, COLORS["amber"])
    _draw_arrow(ax, 12.78, 1.85, 13.14, 1.56, COLORS["crimson"])

    out_path = fig_dir / "meth_fig3_training_and_4mode_inference.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    return out_path


def main() -> None:
    t0 = time.time()
    fig_dir = config.RESULTS_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    outputs = [
        generate_meth_fig1(fig_dir),
        generate_meth_fig2(fig_dir),
        generate_meth_fig3(fig_dir),
    ]
    for p in outputs:
        kb = p.stat().st_size / 1024.0
        print(f"  [OK] {p.name:46s} ({kb:6.1f} KB, 300 DPI)")
    print(
        f"\nGenerated all 3 methodology & architecture artwork figures in {time.time() - t0:.2f}s."
    )


if __name__ == "__main__":
    main()
