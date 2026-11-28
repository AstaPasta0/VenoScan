import config  # Initializes portable paths & local .cache/ first

import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from tqdm import tqdm

from evaluate import (
    ENSEMBLE_EXPS,
    apply_country_prior_to_logits,
    apply_dual_head_calibrator,
    apply_single_head_calibrator,
    build_country_log_priors,
    compute_obs_level_eval,
    df_to_markdown,
)


def binary_metrics_fast(
    y: np.ndarray, probs: np.ndarray, tau: float
) -> tuple[float, float, float, float]:
    """Return (acc_pct, recall_pct, f1, cost_per_1k)."""
    preds = probs >= tau
    y1 = y == 1
    y0 = ~y1
    tp = int(np.sum(y1 & preds))
    fn = int(np.sum(y1 & ~preds))
    fp = int(np.sum(y0 & preds))
    tn = int(np.sum(y0 & ~preds))
    n = len(y)
    acc = 100.0 * (tp + tn) / n
    rec = 100.0 * tp / max(1, tp + fn)
    prec = tp / max(1, tp + fp)
    rec_01 = tp / max(1, tp + fn)
    f1 = (2.0 * prec * rec_01) / max(1e-12, prec + rec_01)
    cost = 1000.0 * (config.FN_COST * fn + config.FP_COST * fp) / n
    return acc, rec, f1, cost


def run_paired_bootstrap(
    y_true: np.ndarray,
    models: dict[str, tuple[np.ndarray, float]],
    n_boot: int = 1000,
    seed: int = 42,
    desc: str = "Bootstrap",
) -> tuple[dict[str, dict], dict[str, dict[str, np.ndarray]]]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    keys = list(models.keys())

    point = {}
    samples = {
        k: {
            m: np.empty(n_boot, dtype=np.float64)
            for m in ("pr_auc", "roc_auc", "acc", "recall", "f1", "cost")
        }
        for k in keys
    }

    for k, (probs, tau) in models.items():
        acc, rec, f1, cost = binary_metrics_fast(y_true, probs, tau)
        point[k] = {
            "pr_auc": float(average_precision_score(y_true, probs)),
            "roc_auc": float(roc_auc_score(y_true, probs)),
            "acc": acc,
            "recall": rec,
            "f1": f1,
            "cost": cost,
        }

    for b in tqdm(range(n_boot), desc=desc, dynamic_ncols=True):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        if yb.min() == yb.max():
            idx = np.arange(n)
            yb = y_true
        for k, (probs, tau) in models.items():
            pb = probs[idx]
            acc, rec, f1, cost = binary_metrics_fast(yb, pb, tau)
            samples[k]["pr_auc"][b] = average_precision_score(yb, pb)
            samples[k]["roc_auc"][b] = roc_auc_score(yb, pb)
            samples[k]["acc"][b] = acc
            samples[k]["recall"][b] = rec
            samples[k]["f1"][b] = f1
            samples[k]["cost"][b] = cost

    return point, samples


def fmt_ci(val: float, arr: np.ndarray, decimals: int = 4) -> str:
    lo, hi = np.percentile(arr, [2.5, 97.5])
    return f"{val:.{decimals}f} [{lo:.{decimals}f}, {hi:.{decimals}f}]"


def paired_p_value(arr_a: np.ndarray, arr_b: np.ndarray) -> float:
    """Two-sided paired bootstrap p-value testing H0: metric(A) == metric(B)."""
    diff = arr_a - arr_b
    n = len(diff)
    p_le = (np.sum(diff <= 0.0) + 1.0) / (n + 1.0)
    p_ge = (np.sum(diff >= 0.0) + 1.0) / (n + 1.0)
    return float(min(1.0, 2.0 * min(p_le, p_ge)))


def fmt_p(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.4f}"


def main():
    t0 = time.time()
    n_boot = 1000
    preds_dir = config.RESULTS_DIR / "preds"

    with open(config.SPECIES_MAP_JSON, "r", encoding="utf-8") as f:
        species_map = json.load(f)
    num_species = int(species_map["num_species"])
    ven_mask_np = np.array(species_map["venomous_mask"], dtype=np.float32)

    with open(
        config.RESULTS_DIR / "calibration_params.json", "r", encoding="utf-8"
    ) as f:
        cal_params = json.load(f)

    train_df = pd.read_csv(config.TRAIN_CSV)
    test_df = pd.read_csv(config.TEST_CSV)
    y_test = test_df["venomous"].to_numpy(dtype=np.int64)

    def load_model_probs(exp_name: str) -> tuple[np.ndarray, float]:
        d = np.load(preds_dir / f"{exp_name}_test.npz")
        cfg = cal_params["models"][exp_name]
        if cfg["dual_head"]:
            probs = apply_dual_head_calibrator(
                d["bin_logit"], d["p_agg"], cfg["calibrator"]
            )
        else:
            probs = apply_single_head_calibrator(d["bin_logit"], cfg["calibrator"])
        return probs, float(cfg["tau_star"])

    # Load individual milestone models
    img_models = {
        "Exp 2: ResNet-50 (Baseline)": load_model_probs("exp2_resnet50"),
        "Exp 3: ConvNeXt-V2-Tiny (Raw)": load_model_probs("exp3_convnextv2_tiny_raw"),
        "Exp 4: ConvNeXt-V2-Tiny (YOLO)": load_model_probs("exp4_convnextv2_tiny_crop"),
        "Exp 5: ConvNeXt-V2-Tiny (Dual-Head)": load_model_probs(
            "exp5_convnextv2_tiny_dual"
        ),
        "Exp 6b: ConvNeXt-V2-Base (384+TTA)": load_model_probs(
            "exp6_convnextv2_base_384"
        ),
        "Exp 7b: EfficientNetV2-M (384+TTA)": load_model_probs("exp7_effnetv2_m_384"),
    }

    # Reconstruct VenoScan & VenoScan-Geo exactly as in evaluate.py
    ens = cal_params["ensemble"]
    e6, e7 = ENSEMBLE_EXPS
    w6, w7 = float(ens["weight_convnext_base"]), float(ens["weight_effnetv2_m"])
    t6 = np.load(preds_dir / f"{e6}_test.npz")
    t7 = np.load(preds_dir / f"{e7}_test.npz")

    bin_ens = w6 * t6["bin_logit"] + w7 * t7["bin_logit"]
    sp_ens = (
        w6 * t6["sp_logits"].astype(np.float32)
        + w7 * t7["sp_logits"].astype(np.float32)
    ).astype(np.float16)

    p_agg_vis, _, _ = apply_country_prior_to_logits(
        sp_ens, test_df["code"], {}, ven_mask_np, beta=0.0
    )
    p_vis_img = apply_dual_head_calibrator(
        bin_ens, p_agg_vis, ens["visual_only"]["calibrator"]
    )
    tau_vis_img = float(ens["visual_only"]["tau_image"])
    tau_vis_obs = float(ens["visual_only"]["tau_obs"])

    priors = build_country_log_priors(
        train_df, num_species, smoothing=float(ens["country_prior"]["smoothing"])
    )
    beta = float(ens["country_prior"]["beta"])
    p_agg_geo, _, _ = apply_country_prior_to_logits(
        sp_ens, test_df["code"], priors, ven_mask_np, beta=beta
    )
    p_geo_img = apply_dual_head_calibrator(
        bin_ens, p_agg_geo, ens["country_prior"]["calibrator"]
    )
    tau_geo_img = float(ens["country_prior"]["tau_image"])
    tau_geo_obs = float(ens["country_prior"]["tau_obs"])

    img_models["VenoScan (Visual, Image)"] = (p_vis_img, tau_vis_img)
    img_models["VenoScan-Geo (ER, Image)"] = (p_geo_img, tau_geo_img)

    # Observation-level arrays (n = 7,816 independent sightings)
    y_obs, p_vis_obs, _, _, _ = compute_obs_level_eval(
        test_df, p_vis_img, None, None, None, 0.0
    )
    y_obs_g, p_geo_obs, _, _, _ = compute_obs_level_eval(
        test_df, p_geo_img, None, None, None, 0.0
    )
    assert np.array_equal(y_obs, y_obs_g)

    obs_models = {
        "VenoScan (Visual, Obs)": (p_vis_obs, tau_vis_obs),
        "VenoScan-Geo (ER, Obs)": (p_geo_obs, tau_geo_obs),
    }

    pt_img, smp_img = run_paired_bootstrap(
        y_test,
        img_models,
        n_boot=n_boot,
        seed=42,
        desc="Image-Level Bootstrap (14,117)",
    )
    pt_obs, smp_obs = run_paired_bootstrap(
        y_obs, obs_models, n_boot=n_boot, seed=42, desc="Obs-Level Bootstrap (7,816)"
    )

    # Build 95% CI summary table
    ci_rows = []
    for level, pt, smp in (
        ("Image (n=14,117)", pt_img, smp_img),
        ("Obs (n=7,816)", pt_obs, smp_obs),
    ):
        for name in pt:
            ci_rows.append(
                {
                    "Model": name,
                    "Level": level,
                    "PR-AUC (95% CI)": fmt_ci(
                        pt[name]["pr_auc"], smp[name]["pr_auc"], 4
                    ),
                    "ROC-AUC (95% CI)": fmt_ci(
                        pt[name]["roc_auc"], smp[name]["roc_auc"], 4
                    ),
                    "Acc% (95% CI)": fmt_ci(pt[name]["acc"], smp[name]["acc"], 2),
                    "Recall% (95% CI)": fmt_ci(
                        pt[name]["recall"], smp[name]["recall"], 2
                    ),
                    "Cost/1k (95% CI)": fmt_ci(pt[name]["cost"], smp[name]["cost"], 2),
                }
            )
    ci_df = pd.DataFrame(ci_rows)

    # Build Paired Hypothesis Significance Table
    pairs_img = [
        (
            "H1: YOLO Cropping",
            "Exp 4: ConvNeXt-V2-Tiny (YOLO)",
            "Exp 3: ConvNeXt-V2-Tiny (Raw)",
        ),
        (
            "H2: Dual-Head + Safe-GeM",
            "Exp 5: ConvNeXt-V2-Tiny (Dual-Head)",
            "Exp 4: ConvNeXt-V2-Tiny (YOLO)",
        ),
        (
            "H3: Hero Backbone vs ResNet-50",
            "Exp 6b: ConvNeXt-V2-Base (384+TTA)",
            "Exp 2: ResNet-50 (Baseline)",
        ),
        (
            "H4a: Ensemble vs ConvNeXt-Base",
            "VenoScan (Visual, Image)",
            "Exp 6b: ConvNeXt-V2-Base (384+TTA)",
        ),
        (
            "H4b: Ensemble vs EffNetV2-M",
            "VenoScan (Visual, Image)",
            "Exp 7b: EfficientNetV2-M (384+TTA)",
        ),
        (
            "H5: Geo Prior (Image Level)",
            "VenoScan-Geo (ER, Image)",
            "VenoScan (Visual, Image)",
        ),
    ]
    sig_rows = []
    for hyp, a, b in pairs_img:
        dpr = pt_img[a]["pr_auc"] - pt_img[b]["pr_auc"]
        dcost = pt_img[a]["cost"] - pt_img[b]["cost"]
        p_pr = paired_p_value(smp_img[a]["pr_auc"], smp_img[b]["pr_auc"])
        p_cost = paired_p_value(smp_img[a]["cost"], smp_img[b]["cost"])
        sig_rows.append(
            {
                "Hypothesis": hyp,
                "Comparison (A vs B)": f"{a} vs {b}",
                "Delta PR-AUC": f"{dpr:+.4f}",
                "p (PR-AUC)": fmt_p(p_pr),
                "Delta Cost/1k": f"{dcost:+.2f}",
                "p (Cost/1k)": fmt_p(p_cost),
            }
        )

    # H6: Observation-level Geo Prior
    a_o, b_o = "VenoScan-Geo (ER, Obs)", "VenoScan (Visual, Obs)"
    sig_rows.append(
        {
            "Hypothesis": "H6: Geo Prior (Observation Level)",
            "Comparison (A vs B)": f"{a_o} vs {b_o}",
            "Delta PR-AUC": f"{pt_obs[a_o]['pr_auc'] - pt_obs[b_o]['pr_auc']:+.4f}",
            "p (PR-AUC)": fmt_p(
                paired_p_value(smp_obs[a_o]["pr_auc"], smp_obs[b_o]["pr_auc"])
            ),
            "Delta Cost/1k": f"{pt_obs[a_o]['cost'] - pt_obs[b_o]['cost']:+.2f}",
            "p (Cost/1k)": fmt_p(
                paired_p_value(smp_obs[a_o]["cost"], smp_obs[b_o]["cost"])
            ),
        }
    )
    sig_df = pd.DataFrame(sig_rows)

    # Save CSV & Markdown reports
    ci_df.to_csv(config.RESULTS_DIR / "bootstrap_ci_test.csv", index=False)
    sig_df.to_csv(config.RESULTS_DIR / "statistical_significance.csv", index=False)

    md_out = (
        "# VenoScan Statistical Rigor (1,000-Resample Paired Bootstrap, Blind Test Set)\n\n"
        "## 1. 95% Confidence Intervals\n\n"
        + df_to_markdown(ci_df)
        + "\n\n## 2. Paired Two-Sided Significance Tests\n\n"
        + df_to_markdown(sig_df)
        + "\n"
    )
    (config.RESULTS_DIR / "statistical_significance.md").write_text(
        md_out, encoding="utf-8"
    )

    print(
        "\n================ 95% BOOTSTRAP CONFIDENCE INTERVALS (B = 1,000) ================"
    )
    print(ci_df.to_string(index=False))
    print(
        "\n================ PAIRED SIGNIFICANCE TESTS (TWO-SIDED p-VALUES) ================"
    )
    print(sig_df.to_string(index=False))
    print(
        f"\nSaved results/bootstrap_ci_test.csv & results/statistical_significance.{{csv,md}} ({time.time() - t0:.1f}s)"
    )


if __name__ == "__main__":
    main()
