import config  # Initializes portable paths & local .cache/ first

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm

import config


def find_image_root(sample_paths: list[str]) -> Path:
    candidates = [
        config.RAW_DIR / "SnakeCLEF2023-medium_size",
        config.RAW_DIR / "SnakeCLEF2023-medium_size" / "SnakeCLEF2023-medium_size",
        config.RAW_DIR,
    ]
    for root in candidates:
        hits = sum((root / p).is_file() for p in sample_paths)
        if hits >= max(1, len(sample_paths) // 2):
            return root

    existing = [p.name for p in config.RAW_DIR.iterdir()]
    raise FileNotFoundError(
        f"Could not locate extracted images matching CSV image_path values. "
        f"Found in {config.RAW_DIR}: {existing}"
    )


def check_image(path: Path) -> str:
    if not path.is_file() or path.stat().st_size == 0:
        return "missing"
    try:
        with Image.open(path) as img:
            img.verify()
        return "ok"
    except Exception:
        return "corrupt"


def audit_dataframe(
    df: pd.DataFrame, img_root: Path, label: str
) -> tuple[pd.DataFrame, dict]:
    paths = [img_root / p for p in df["image_path"]]
    with ThreadPoolExecutor(max_workers=16) as pool:
        statuses = list(
            tqdm(
                pool.map(check_image, paths), total=len(paths), desc=f"Auditing {label}"
            )
        )

    df = df.copy()
    df["_status"] = statuses
    counts = df["_status"].value_counts().to_dict()
    clean_df = (
        df[df["_status"] == "ok"].drop(columns=["_status"]).reset_index(drop=True)
    )

    stats = {
        "raw_rows": int(len(df)),
        "valid": int(counts.get("ok", 0)),
        "missing": int(counts.get("missing", 0)),
        "corrupt": int(counts.get("corrupt", 0)),
    }
    return clean_df, stats


def main():
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    train_meta = pd.read_csv(config.RAW_DIR / "SnakeCLEF2023-TrainMetadata-iNat.csv")
    test_meta = pd.read_csv(config.RAW_DIR / "SnakeCLEF2023-ValMetadata.csv")
    ven_df = pd.read_csv(config.RAW_DIR / "venomous_status_list.csv")

    # Attach binary venomous target (MIVS: 1 = venomous, 0 = harmless)
    ven_map = dict(zip(ven_df["class_id"], ven_df["MIVS"]))
    for df in (train_meta, test_meta):
        df["observation_id"] = df["observation_id"].astype(str)
        df["venomous"] = df["class_id"].map(ven_map)

    train_meta = train_meta.dropna(subset=["venomous"]).copy()
    test_meta = test_meta.dropna(subset=["venomous"]).copy()
    train_meta["venomous"] = train_meta["venomous"].astype(int)
    test_meta["venomous"] = test_meta["venomous"].astype(int)

    # Locate extracted image folder and verify files on disk
    img_root = find_image_root(train_meta["image_path"].head(50).tolist())
    print(f"Image root detected: {img_root}")

    train_pool, train_audit = audit_dataframe(train_meta, img_root, "train pool")
    test_df, test_audit = audit_dataframe(test_meta, img_root, "official test")

    # Guarantee zero observation_id leakage between train pool and official test
    test_obs = set(test_df["observation_id"])
    overlap_mask = train_pool["observation_id"].isin(test_obs)
    overlap_count = int(overlap_mask.sum())
    if overlap_count > 0:
        train_pool = train_pool[~overlap_mask].reset_index(drop=True)

    # Leakage-free Train / Val split (~85.7% / 14.3%) grouped by observation_id
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=config.SEED)
    train_idx, val_idx = next(
        sgkf.split(train_pool, train_pool["venomous"], train_pool["observation_id"])
    )
    train_df = train_pool.iloc[train_idx].reset_index(drop=True)
    val_df = train_pool.iloc[val_idx].reset_index(drop=True)

    # Verify zero observation overlap across all three splits
    tr_obs, va_obs, te_obs = (
        set(train_df["observation_id"]),
        set(val_df["observation_id"]),
        set(test_df["observation_id"]),
    )
    assert len(tr_obs & va_obs) == 0, "Observation leakage between train and val!"
    assert len(tr_obs & te_obs) == 0, "Observation leakage between train and test!"
    assert len(va_obs & te_obs) == 0, "Observation leakage between val and test!"

    # Build contiguous species index (0..K-1) from train set only
    train_class_ids = sorted(train_df["class_id"].unique().tolist())
    class_id_to_idx = {int(cid): idx for idx, cid in enumerate(train_class_ids)}
    idx_to_class_id = {idx: int(cid) for cid, idx in class_id_to_idx.items()}

    cid_to_name = (
        train_df.drop_duplicates("class_id")
        .set_index("class_id")["binomial_name"]
        .to_dict()
    )
    idx_to_binomial = {
        idx: str(cid_to_name[cid]) for idx, cid in idx_to_class_id.items()
    }
    venomous_mask = [
        int(ven_map[idx_to_class_id[i]]) for i in range(len(train_class_ids))
    ]

    # Map species_idx (-100 marks unseen species in val/test for CrossEntropyLoss ignore_index)
    for df in (train_df, val_df, test_df):
        df["species_idx"] = df["class_id"].map(class_id_to_idx).fillna(-100).astype(int)

    cols = [
        "observation_id",
        "class_id",
        "species_idx",
        "binomial_name",
        "code",
        "venomous",
        "image_path",
    ]
    train_df[cols].to_csv(config.PROCESSED_DIR / "train.csv", index=False)
    val_df[cols].to_csv(config.PROCESSED_DIR / "val.csv", index=False)
    test_df[cols].to_csv(config.PROCESSED_DIR / "test.csv", index=False)

    species_map = {
        "num_species": len(train_class_ids),
        "class_id_to_idx": {str(k): v for k, v in class_id_to_idx.items()},
        "idx_to_class_id": {str(k): v for k, v in idx_to_class_id.items()},
        "idx_to_binomial": {str(k): v for k, v in idx_to_binomial.items()},
        "venomous_mask": venomous_mask,
    }
    with open(config.PROCESSED_DIR / "species_map.json", "w", encoding="utf-8") as f:
        json.dump(species_map, f, indent=2)

    def split_stats(df: pd.DataFrame) -> dict:
        v_count = int((df["venomous"] == 1).sum())
        h_count = int((df["venomous"] == 0).sum())
        return {
            "images": int(len(df)),
            "observations": int(df["observation_id"].nunique()),
            "species": int(df["class_id"].nunique()),
            "unseen_species_images": int((df["species_idx"] == -100).sum()),
            "harmless": h_count,
            "venomous": v_count,
            "venomous_pct": round(100.0 * v_count / len(df), 2),
        }

    summary = {
        "image_root": str(img_root),
        "audit_train_pool": train_audit,
        "audit_official_test": test_audit,
        "dropped_test_overlap_rows": overlap_count,
        "num_train_species": len(train_class_ids),
        "splits": {
            "train": split_stats(train_df),
            "val": split_stats(val_df),
            "test": split_stats(test_df),
        },
    }
    with open(
        config.PROCESSED_DIR / "dataset_summary.json", "w", encoding="utf-8"
    ) as f:
        json.dump(summary, f, indent=2)

    print("\nData preparation complete. Summary:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
