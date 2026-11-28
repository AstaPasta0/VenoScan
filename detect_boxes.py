import config  # Initializes portable paths & local .cache/ first

import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import torch
from PIL import Image, ImageOps
from tqdm import tqdm
from ultralytics import YOLO

import config


def load_rgb_image(rel_path: str) -> tuple[str, Image.Image]:
    full_path = config.IMAGE_ROOT / rel_path
    with Image.open(full_path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        img.load()
    return rel_path, img


def load_yolo_model() -> tuple[YOLO, int, int | None]:
    config.YOLO_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    if config.YOLO_WEIGHTS.exists():
        model = YOLO(str(config.YOLO_WEIGHTS))
    else:
        model = YOLO("yolov8m-oiv7.pt")
        local_dl = Path("yolov8m-oiv7.pt")
        if local_dl.exists():
            shutil.move(str(local_dl), str(config.YOLO_WEIGHTS))
            model = YOLO(str(config.YOLO_WEIGHTS))

    name_to_id = {name.lower(): idx for idx, name in model.names.items()}
    if "snake" not in name_to_id:
        raise RuntimeError(
            f"'Snake' class not found in YOLO model names: {list(model.names.values())[:10]}"
        )

    snake_id = name_to_id["snake"]
    reptile_id = name_to_id.get("reptile", None)
    return model, snake_id, reptile_id


def pick_best_box(
    result, snake_id: int, reptile_id: int | None, w: int, h: int
) -> dict:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return {
            "img_w": w,
            "img_h": h,
            "x1": 0.0,
            "y1": 0.0,
            "x2": float(w),
            "y2": float(h),
            "conf": 0.0,
            "label": "none",
            "area_ratio": 1.0,
        }

    cls_arr = boxes.cls.cpu().numpy().astype(int)
    conf_arr = boxes.conf.cpu().numpy()
    xyxy_arr = boxes.xyxy.cpu().numpy()

    # Priority 1: highest-confidence Snake detection
    snake_idxs = [i for i, c in enumerate(cls_arr) if c == snake_id]
    if snake_idxs:
        best_i = max(snake_idxs, key=lambda i: conf_arr[i])
        label = "snake"
    elif reptile_id is not None:
        rep_idxs = [i for i, c in enumerate(cls_arr) if c == reptile_id]
        if rep_idxs:
            best_i = max(rep_idxs, key=lambda i: conf_arr[i])
            label = "reptile"
        else:
            return {
                "img_w": w,
                "img_h": h,
                "x1": 0.0,
                "y1": 0.0,
                "x2": float(w),
                "y2": float(h),
                "conf": 0.0,
                "label": "none",
                "area_ratio": 1.0,
            }
    else:
        return {
            "img_w": w,
            "img_h": h,
            "x1": 0.0,
            "y1": 0.0,
            "x2": float(w),
            "y2": float(h),
            "conf": 0.0,
            "label": "none",
            "area_ratio": 1.0,
        }

    x1, y1, x2, y2 = xyxy_arr[best_i].tolist()
    x1 = max(0.0, min(float(w), x1))
    y1 = max(0.0, min(float(h), y1))
    x2 = max(0.0, min(float(w), x2))
    y2 = max(0.0, min(float(h), y2))

    box_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    img_area = max(1.0, float(w * h))
    area_ratio = box_area / img_area

    return {
        "img_w": w,
        "img_h": h,
        "x1": round(x1, 1),
        "y1": round(y1, 1),
        "x2": round(x2, 1),
        "y2": round(y2, 1),
        "conf": round(float(conf_arr[best_i]), 4),
        "label": label,
        "area_ratio": round(area_ratio, 4),
    }


def main():
    all_dfs = [
        pd.read_csv(p, usecols=["image_path"])
        for p in (config.TRAIN_CSV, config.VAL_CSV, config.TEST_CSV)
    ]
    all_paths = (
        pd.concat(all_dfs, ignore_index=True)["image_path"].drop_duplicates().tolist()
    )

    # Resume support: skip already processed paths
    done_paths = set()
    write_header = True
    if config.BOXES_CSV.exists():
        existing = pd.read_csv(config.BOXES_CSV, usecols=["image_path"])
        done_paths = set(existing["image_path"].tolist())
        write_header = False
        print(f"Resuming: {len(done_paths):,} images already processed.")

    remaining = [p for p in all_paths if p not in done_paths]
    print(f"Total unique images: {len(all_paths):,} | Remaining: {len(remaining):,}")

    if remaining:
        model, snake_id, reptile_id = load_yolo_model()
        target_classes = [snake_id] + ([reptile_id] if reptile_id is not None else [])
        print(
            f"Loaded {config.YOLO_WEIGHTS.name} | Snake ID={snake_id}, Reptile ID={reptile_id}"
        )

        batch_size = 64
        flush_every = 2048
        buffer = []

        with ThreadPoolExecutor(max_workers=8) as pool, torch.inference_mode():
            pbar = tqdm(total=len(remaining), desc="Detecting snake boxes", unit="img")
            for start in range(0, len(remaining), batch_size):
                batch_rel = remaining[start : start + batch_size]
                loaded = list(pool.map(load_rgb_image, batch_rel))
                imgs = [item[1] for item in loaded]

                results = model.predict(
                    imgs,
                    imgsz=512,
                    conf=config.YOLO_SAVE_CONF,
                    classes=target_classes,
                    device=(0 if config.DEVICE == "cuda" else config.DEVICE),
                    verbose=False,
                )

                for (rel_path, img), res in zip(loaded, results):
                    w, h = img.size
                    row = pick_best_box(res, snake_id, reptile_id, w, h)
                    row["image_path"] = rel_path
                    buffer.append(row)

                pbar.update(len(batch_rel))

                if len(buffer) >= flush_every:
                    out_df = pd.DataFrame(buffer)[
                        [
                            "image_path",
                            "img_w",
                            "img_h",
                            "x1",
                            "y1",
                            "x2",
                            "y2",
                            "conf",
                            "label",
                            "area_ratio",
                        ]
                    ]
                    out_df.to_csv(
                        config.BOXES_CSV, mode="a", header=write_header, index=False
                    )
                    write_header = False
                    buffer.clear()

            if buffer:
                out_df = pd.DataFrame(buffer)[
                    [
                        "image_path",
                        "img_w",
                        "img_h",
                        "x1",
                        "y1",
                        "x2",
                        "y2",
                        "conf",
                        "label",
                        "area_ratio",
                    ]
                ]
                out_df.to_csv(
                    config.BOXES_CSV, mode="a", header=write_header, index=False
                )
                buffer.clear()
            pbar.close()

    # Final verification & summary stats for your paper
    final_df = pd.read_csv(config.BOXES_CSV).drop_duplicates(
        subset=["image_path"], keep="last"
    )
    final_df.to_csv(config.BOXES_CSV, index=False)

    active = final_df[final_df["conf"] >= config.YOLO_USE_CONF]
    snake_hits = (active["label"] == "snake").sum()
    reptile_hits = (active["label"] == "reptile").sum()
    fallback = len(final_df) - len(active)
    avg_bg_removed = (1.0 - active["area_ratio"].mean()) * 100.0 if len(active) else 0.0

    print("\nBounding-box localization complete:")
    print(
        f"  Saved to:             {config.BOXES_CSV} ({config.BOXES_CSV.stat().st_size / 1024**2:.1f} MB)"
    )
    print(f"  Total images:         {len(final_df):,}")
    print(
        f"  Snake detections:     {snake_hits:,} ({100.0 * snake_hits / len(final_df):.2f}%)"
    )
    print(
        f"  Reptile fallbacks:    {reptile_hits:,} ({100.0 * reptile_hits / len(final_df):.2f}%)"
    )
    print(
        f"  Full-image fallbacks: {fallback:,} ({100.0 * fallback / len(final_df):.2f}%)"
    )
    print(
        f"  Avg background cut:   {avg_bg_removed:.1f}% (on detected boxes at conf >= {config.YOLO_USE_CONF})"
    )


if __name__ == "__main__":
    main()
