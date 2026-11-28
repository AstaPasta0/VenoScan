import config  # Initializes portable paths & local .cache/ first

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

from evaluate import build_country_log_priors
from species_kb import SPECIES_DB

INVALID_CODES = {"", "UNKNOWN", "NAN", "NONE"}


def clean_country_code(val) -> str:
    if pd.isna(val):
        return ""
    c = str(val).strip().upper()
    return "" if c in INVALID_CODES else c


def export_fp16_ema(src_ckpt: Path, dst_ckpt: Path) -> None:
    ckpt = torch.load(src_ckpt, map_location="cpu", weights_only=False)
    state = ckpt.get("ema_state") or ckpt["model_state"]
    compact_state = {
        k: (v.half() if torch.is_floating_point(v) else v) for k, v in state.items()
    }
    payload = {
        "ema_state": compact_state,
        "exp_cfg": ckpt["exp_cfg"],
        "mean": ckpt["mean"],
        "std": ckpt["std"],
    }
    torch.save(payload, dst_ckpt)
    src_mb = src_ckpt.stat().st_size / (1024**2)
    dst_mb = dst_ckpt.stat().st_size / (1024**2)
    print(
        f"Exported {dst_ckpt.name}: {src_mb:.1f} MB -> {dst_mb:.1f} MB ({src_mb / dst_mb:.1f}x smaller)"
    )


def build_demo_pack(per_class: int = 12) -> None:
    """Create a ~1.5 MB curated blind-test specimen pack for GitHub & collaborator PCs."""
    if not config.TEST_CSV.exists() or not config.IMAGE_ROOT.exists():
        print(
            "[Skip] Full blind test set not found locally; skipping demo_samples export."
        )
        return

    demo_dir = config.ROOT / "demo_samples"
    img_dir = demo_dir / "images"
    if demo_dir.exists():
        shutil.rmtree(demo_dir)
    img_dir.mkdir(parents=True, exist_ok=True)

    test_df = pd.read_csv(config.TEST_CSV)
    boxes_df = pd.read_csv(config.BOXES_CSV) if config.BOXES_CSV.exists() else None
    conf_map = (
        dict(zip(boxes_df["image_path"], boxes_df["conf"]))
        if boxes_df is not None
        else {}
    )
    test_df["yolo_conf"] = test_df["image_path"].map(conf_map).fillna(0.0)

    # Pick the single cleanest (highest YOLO-conf) image per observation_id
    obs_rows = []
    for oid, grp in test_df.groupby("observation_id"):
        grp_sorted = grp.sort_values("yolo_conf", ascending=False)
        best = grp_sorted.iloc[0]
        binom = str(best["binomial_name"]).strip()
        ven = int(best["venomous"])
        in_db = binom in SPECIES_DB
        if in_db:
            db_is_ven = "Non-Venomous" not in SPECIES_DB[binom][2]
            # Skip upstream SnakeCLEF/WHO synonym contradictions (e.g., Macrovipera lebetinus)
            if db_is_ven != (ven == 1):
                continue

        obs_rows.append(
            {
                "observation_id": str(oid),
                "binomial_name": binom,
                "venomous": ven,
                "code": clean_country_code(best.get("code")),
                "in_kb": in_db,
                "best_conf": float(best["yolo_conf"]),
                "image_path": str(best["image_path"]),
            }
        )

    obs_df = pd.DataFrame(obs_rows)
    selected = []
    for ven_flag in (1, 0):
        sub = obs_df[obs_df["venomous"] == ven_flag].sort_values(
            by=["in_kb", "best_conf"], ascending=[False, False]
        )
        seen_species = set()
        picked_cls = []
        for row in sub.itertuples():
            if len(picked_cls) >= per_class:
                break
            if row.binomial_name in seen_species:
                continue
            if not (config.IMAGE_ROOT / row.image_path).exists():
                continue
            seen_species.add(row.binomial_name)
            picked_cls.append(row)
        selected.extend(picked_cls)

    manifest = []
    for idx, row in enumerate(selected, start=1):
        tag = "ven" if row.venomous == 1 else "harm"
        safe_sp = row.binomial_name.lower().replace(" ", "_")
        dst_name = f"{tag}_{idx:02d}_{safe_sp}.jpg"
        dst_file = img_dir / dst_name
        with Image.open(config.IMAGE_ROOT / row.image_path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((640, 640), Image.Resampling.LANCZOS)
            im.save(dst_file, format="JPEG", quality=88, optimize=True)

        manifest.append(
            {
                "id": f"{tag}_{idx:02d}",
                "observation_id": row.observation_id,
                "binomial_name": row.binomial_name,
                "venomous": row.venomous,
                "code": row.code,
                "images": [f"images/{dst_name}"],
            }
        )

    with open(demo_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump({"specimens": manifest}, f, indent=2)

    total_mb = sum(p.stat().st_size for p in demo_dir.rglob("*") if p.is_file()) / (
        1024**2
    )
    print(
        f"Exported demo_samples/ ({len(manifest)} blind-test specimens, 1 photo each): {total_mb:.2f} MB"
    )


def main():
    rel_dir = config.RELEASE_DIR
    rel_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy species_map.json & calibration_params.json
    shutil.copy2(
        config.PROCESSED_DIR / "species_map.json", rel_dir / "species_map.json"
    )
    shutil.copy2(
        config.RESULTS_DIR / "calibration_params.json",
        rel_dir / "calibration_params.json",
    )

    with open(rel_dir / "species_map.json", "r", encoding="utf-8") as f:
        num_species = int(json.load(f)["num_species"])
    with open(rel_dir / "calibration_params.json", "r", encoding="utf-8") as f:
        smoothing = float(json.load(f)["ensemble"]["country_prior"]["smoothing"])

    # 2. Export compact Bayesian country priors (~0.47 MB, 209 valid ISO-2 countries)
    train_df = pd.read_csv(config.TRAIN_CSV)
    priors_dict = build_country_log_priors(train_df, num_species, smoothing=smoothing)
    codes = np.array(sorted(priors_dict.keys()))
    mat = np.stack([priors_dict[c] for c in codes], axis=0).astype(np.float16)
    np.savez_compressed(rel_dir / "country_priors.npz", codes=codes, log_priors=mat)
    npz_mb = (rel_dir / "country_priors.npz").stat().st_size / (1024**2)
    print(f"Exported country_priors.npz ({len(codes)} countries): {npz_mb:.2f} MB")

    # 3. Export compact fp16 EMA weights for both ensemble members
    export_fp16_ema(
        config.CHECKPOINTS_DIR / "exp6_convnextv2_base_384" / "best.pt",
        rel_dir / "venoscan_convnextv2_base_384_fp16.pt",
    )
    export_fp16_ema(
        config.CHECKPOINTS_DIR / "exp7_effnetv2_m_384" / "best.pt",
        rel_dir / "venoscan_effnetv2_m_384_fp16.pt",
    )

    # 4. Copy YOLO weights
    yolo_src = config.CHECKPOINTS_DIR / "yolov8m-oiv7.pt"
    yolo_dst = rel_dir / "yolov8m-oiv7.pt"
    if yolo_src.exists() and not yolo_dst.exists():
        shutil.copy2(yolo_src, yolo_dst)
        print(f"Copied yolov8m-oiv7.pt: {yolo_dst.stat().st_size / (1024 ** 2):.1f} MB")

    # 5. Export curated portable blind-test demo pack
    build_demo_pack(per_class=12)

    total_mb = sum(p.stat().st_size for p in rel_dir.iterdir() if p.is_file()) / (
        1024**2
    )
    print(f"\nStandalone release bundle ready in {rel_dir} (Total: {total_mb:.1f} MB)")


if __name__ == "__main__":
    main()
