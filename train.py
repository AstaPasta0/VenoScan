import config  # Initializes portable paths & local .cache/ first

import argparse
import contextlib
import json
import math
import random
import shutil
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    recall_score,
    roc_auc_score,
)
from timm.utils import ModelEmaV3
from torch.utils.data import DataLoader
from tqdm import tqdm

import config
from dataset import (
    SnakeDataset,
    build_species_sampler,
    build_transforms,
    load_box_lookup,
    worker_init_fn,
)
from model import ClinicalDualHeadLoss, StandardBinaryLoss, create_model

EXPERIMENTS = {
    "exp1_custom_cnn": {
        "arch": "custom_cnn",
        "use_crops": False,
        "dual_head": False,
        "use_sampler": False,
        "img_size": 224,
        "batch_size": 64,
        "grad_accum": 1,
        "warmup_epochs": 0,
        "epochs": 15,
        "lr": 1e-3,
        "head_lr": 1e-3,
        "grad_ckpt": False,
    },
    "exp2_resnet50": {
        "arch": "resnet50",
        "use_crops": False,
        "dual_head": False,
        "use_sampler": False,
        "img_size": 224,
        "batch_size": 64,
        "grad_accum": 1,
        "warmup_epochs": 1,
        "epochs": 12,
        "lr": 1e-4,
        "head_lr": 1e-3,
        "grad_ckpt": False,
    },
    "exp3_convnextv2_tiny_raw": {
        "arch": "convnextv2_tiny",
        "use_crops": False,
        "dual_head": False,
        "use_sampler": False,
        "img_size": 224,
        "batch_size": 64,
        "grad_accum": 1,
        "warmup_epochs": 1,
        "epochs": 12,
        "lr": 5e-5,
        "head_lr": 5e-4,
        "grad_ckpt": False,
    },
    "exp4_convnextv2_tiny_crop": {
        "arch": "convnextv2_tiny",
        "use_crops": True,
        "dual_head": False,
        "use_sampler": False,
        "img_size": 224,
        "batch_size": 64,
        "grad_accum": 1,
        "warmup_epochs": 1,
        "epochs": 12,
        "lr": 5e-5,
        "head_lr": 5e-4,
        "grad_ckpt": False,
    },
    "exp5_convnextv2_tiny_dual": {
        "arch": "convnextv2_tiny",
        "use_crops": True,
        "dual_head": True,
        "use_sampler": True,
        "img_size": 224,
        "batch_size": 64,
        "grad_accum": 1,
        "warmup_epochs": 2,
        "epochs": 16,
        "lr": 5e-5,
        "head_lr": 3e-4,
        "grad_ckpt": False,
    },
    "exp6_convnextv2_base_224": {
        "arch": "convnextv2_base",
        "use_crops": True,
        "dual_head": True,
        "use_sampler": True,
        "img_size": 224,
        "batch_size": 32,
        "grad_accum": 2,
        "warmup_epochs": 2,
        "epochs": 16,
        "lr": 4e-5,
        "head_lr": 3e-4,
        "grad_ckpt": False,
    },
    "exp6_convnextv2_base_384": {
        "arch": "convnextv2_base",
        "use_crops": True,
        "dual_head": True,
        "use_sampler": True,
        "img_size": 384,
        "batch_size": 8,
        "grad_accum": 8,
        "warmup_epochs": 0,
        "epochs": 4,
        "lr": 1e-5,
        "head_lr": 5e-5,
        "grad_ckpt": True,
        "light_aug": True,
        "init_from": "exp6_convnextv2_base_224",
    },
    "exp7_effnetv2_m_224": {
        "arch": "efficientnetv2_m",
        "use_crops": True,
        "dual_head": True,
        "use_sampler": True,
        "img_size": 224,
        "batch_size": 32,
        "grad_accum": 2,
        "warmup_epochs": 2,
        "epochs": 16,
        "lr": 6e-5,
        "head_lr": 3e-4,
        "grad_ckpt": False,
    },
    "exp7_effnetv2_m_384": {
        "arch": "efficientnetv2_m",
        "use_crops": True,
        "dual_head": True,
        "use_sampler": True,
        "img_size": 384,
        "batch_size": 12,
        "grad_accum": 6,
        "warmup_epochs": 0,
        "epochs": 4,
        "lr": 1.5e-5,
        "head_lr": 6e-5,
        "grad_ckpt": True,
        "light_aug": True,
        "init_from": "exp7_effnetv2_m_224",
    },
}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_layer_lr_scale(param_name: str) -> float:
    if not param_name.startswith("backbone."):
        return 1.0
    rel = param_name[len("backbone.") :]

    # ConvNeXt-V2 (stages.0 .. stages.3)
    if (
        rel.startswith("stages.3.")
        or rel.startswith("norm_pre")
        or rel.startswith("head.")
    ):
        return 1.0
    if rel.startswith("stages.2."):
        return config.LLRD
    if rel.startswith("stages.1."):
        return config.LLRD**2
    if rel.startswith(("stem.", "stages.0.")):
        return config.LLRD**3

    # ResNet-50 (layer1 .. layer4)
    if rel.startswith("layer4."):
        return 1.0
    if rel.startswith("layer3."):
        return config.LLRD
    if rel.startswith("layer2."):
        return config.LLRD**2
    if rel.startswith(("conv1.", "bn1.", "layer1.")):
        return config.LLRD**3

    # EfficientNetV2-M (blocks.0 .. blocks.6)
    if rel.startswith(("blocks.5.", "blocks.6.", "conv_head.", "bn2.")):
        return 1.0
    if rel.startswith(("blocks.3.", "blocks.4.")):
        return config.LLRD
    if rel.startswith("blocks.2."):
        return config.LLRD**2
    if rel.startswith(("conv_stem.", "bn1.", "blocks.0.", "blocks.1.")):
        return config.LLRD**3

    return 1.0


def build_optimizer(
    model: nn.Module, backbone_lr: float, head_lr: float, weight_decay: float = 1e-2
):
    groups = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_no_decay = (
            (param.ndim <= 1)
            or name.endswith(".bias")
            or ("norm" in name.lower())
            or ("grn" in name.lower())
        )
        wd = 0.0 if is_no_decay else weight_decay

        if name.startswith("backbone."):
            lr = backbone_lr * get_layer_lr_scale(name)
        else:
            lr = head_lr

        key = (round(lr, 10), wd)
        if key not in groups:
            groups[key] = {"params": [], "lr": lr, "weight_decay": wd}
        groups[key]["params"].append(param)

    return torch.optim.AdamW(list(groups.values()))


def build_cosine_scheduler(
    optimizer: torch.optim.Optimizer, total_steps: int, warmup_ratio: float = 0.05
):
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def set_backbone_frozen(model: nn.Module, freeze: bool) -> None:
    if not hasattr(model, "backbone"):
        return
    for p in model.backbone.parameters():
        p.requires_grad = not freeze


@torch.inference_mode()
def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    venomous_mask: torch.Tensor,
    dual_head: bool,
    max_batches: int | None = None,
) -> dict:
    model.eval()
    total_loss = 0.0
    n_samples = 0

    all_probs = []
    all_y_bin = []
    sp_correct = 0
    sp_total = 0

    for step, (x, y_bin, y_sp) in enumerate(loader):
        if max_batches is not None and step >= max_batches:
            break
        x = x.to(config.DEVICE, non_blocking=True)
        y_bin = y_bin.to(config.DEVICE, non_blocking=True)
        y_sp = y_sp.to(config.DEVICE, non_blocking=True)

        with (torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=config.USE_BF16) if config.DEVICE == "cuda" else contextlib.nullcontext()):
            out = model(x)
        loss = criterion(out, y_bin, y_sp)

        bs = x.size(0)
        total_loss += loss.item() * bs
        n_samples += bs

        p_bin = torch.sigmoid(out["bin_logit"].float())
        if dual_head and out["species_logit"] is not None:
            p_sp = torch.softmax(out["species_logit"].float(), dim=-1)
            p_agg = (p_sp * venomous_mask).sum(dim=-1)
            prob = 0.5 * p_bin + 0.5 * p_agg

            valid = y_sp >= 0
            if valid.any():
                preds_sp = out["species_logit"][valid].argmax(dim=-1)
                sp_correct += int((preds_sp == y_sp[valid]).sum().item())
                sp_total += int(valid.sum().item())
        else:
            prob = p_bin

        all_probs.append(prob.cpu().numpy())
        all_y_bin.append(y_bin.cpu().numpy())

    probs = np.concatenate(all_probs)
    y_true = np.concatenate(all_y_bin).astype(int)
    preds = (probs >= 0.5).astype(int)

    fn = int(((y_true == 1) & (preds == 0)).sum())
    fp = int(((y_true == 0) & (preds == 1)).sum())
    clinical_cost = config.FN_COST * fn + config.FP_COST * fp

    has_both = len(np.unique(y_true)) == 2
    return {
        "val_loss": round(total_loss / max(1, n_samples), 5),
        "val_pr_auc": round(
            float(average_precision_score(y_true, probs)) if has_both else 0.0, 5
        ),
        "val_roc_auc": round(
            float(roc_auc_score(y_true, probs)) if has_both else 0.0, 5
        ),
        "val_f1": round(float(f1_score(y_true, preds, zero_division=0)), 5),
        "val_recall": round(float(recall_score(y_true, preds, zero_division=0)), 5),
        "val_fn": fn,
        "val_fp": fp,
        "val_cost_per_1k": round(1000.0 * clinical_cost / max(1, len(y_true)), 2),
        "val_sp_top1": round(sp_correct / max(1, sp_total), 5) if sp_total > 0 else 0.0,
    }


def train_one_epoch(
    model: nn.Module,
    ema: ModelEmaV3 | None,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    grad_accum: int,
    epoch_label: str,
    max_batches: int | None = None,
    freeze_backbone: bool = False,
) -> float:
    model.train()
    if freeze_backbone and hasattr(model, "backbone"):
        model.backbone.eval()

    optimizer.zero_grad(set_to_none=True)
    running_loss = 0.0
    n_samples = 0

    total_batches = (
        len(loader) if max_batches is None else min(len(loader), max_batches)
    )
    pbar = tqdm(
        enumerate(loader, start=1), total=total_batches, desc=epoch_label, leave=False
    )

    for step, (x, y_bin, y_sp) in pbar:
        if max_batches is not None and step > max_batches:
            break
        x = x.to(config.DEVICE, non_blocking=True)
        y_bin = y_bin.to(config.DEVICE, non_blocking=True)
        y_sp = y_sp.to(config.DEVICE, non_blocking=True)

        with (torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=config.USE_BF16) if config.DEVICE == "cuda" else contextlib.nullcontext()):
            out = model(x)
        loss = criterion(out, y_bin, y_sp)
        (loss / grad_accum).backward()

        bs = x.size(0)
        running_loss += loss.item() * bs
        n_samples += bs

        if step % grad_accum == 0 or step == total_batches:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if scheduler is not None:
                scheduler.step()
            if ema is not None:
                ema.update(model)

        if step % 50 == 0 or step == total_batches:
            pbar.set_postfix(loss=f"{running_loss / max(1, n_samples):.4f}")

    pbar.close()
    return round(running_loss / max(1, n_samples), 5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--exp", type=str, required=True, choices=list(EXPERIMENTS.keys())
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    cv2.setNumThreads(0)
    seed_everything(config.SEED)
    if config.DEVICE == "cuda":
        torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    exp_cfg = dict(EXPERIMENTS[args.exp])
    if args.epochs is not None:
        exp_cfg["epochs"] = args.epochs
    if args.smoke_test:
        exp_cfg["warmup_epochs"] = min(1, exp_cfg["warmup_epochs"])
        exp_cfg["epochs"] = 1

    with open(config.SPECIES_MAP_JSON, "r", encoding="utf-8") as f:
        species_map = json.load(f)
    num_species = int(species_map["num_species"])
    venomous_mask_list = species_map["venomous_mask"]
    venomous_mask_t = torch.tensor(
        venomous_mask_list, dtype=torch.float32, device=config.DEVICE
    )

    model, mean, std = create_model(
        arch=exp_cfg["arch"],
        num_species=num_species,
        dual_head=exp_cfg["dual_head"],
        pretrained=(not args.smoke_test) if exp_cfg["arch"] != "custom_cnn" else False,
        grad_checkpointing=exp_cfg["grad_ckpt"],
    )
    model = model.to(config.DEVICE)

    # Load Stage-2 best weights for Stage-3 384px polish runs
    if "init_from" in exp_cfg and not args.resume and not args.smoke_test:
        src_ckpt = config.CHECKPOINTS_DIR / exp_cfg["init_from"] / "best.pt"
        if not src_ckpt.exists():
            raise FileNotFoundError(
                f"Required Stage-2 checkpoint not found: {src_ckpt}"
            )
        ckpt = torch.load(src_ckpt, map_location=config.DEVICE, weights_only=False)
        state = ckpt.get("ema_state") or ckpt["model_state"]
        model.load_state_dict(state)
        print(f"Initialized weights from {src_ckpt}")

    ema = (
        ModelEmaV3(model, decay=0.9992, use_warmup=True, warmup_power=0.75)
        if not args.smoke_test
        else None
    )
    criterion = (
        ClinicalDualHeadLoss(venomous_mask_list).to(config.DEVICE)
        if exp_cfg["dual_head"]
        else StandardBinaryLoss().to(config.DEVICE)
    )

    train_df = pd.read_csv(config.TRAIN_CSV)
    val_df = pd.read_csv(config.VAL_CSV)
    box_lookup = load_box_lookup(config.BOXES_CSV) if exp_cfg["use_crops"] else None

    train_tf = build_transforms(
        exp_cfg["img_size"],
        mean,
        std,
        is_train=True,
        light_aug=exp_cfg.get("light_aug", False),
    )
    val_tf = build_transforms(exp_cfg["img_size"], mean, std, is_train=False)

    train_ds = SnakeDataset(
        train_df,
        config.IMAGE_ROOT,
        train_tf,
        exp_cfg["use_crops"],
        box_lookup,
        is_train=True,
    )
    val_ds = SnakeDataset(
        val_df,
        config.IMAGE_ROOT,
        val_tf,
        exp_cfg["use_crops"],
        box_lookup,
        is_train=False,
    )

    sampler = build_species_sampler(train_df) if exp_cfg["use_sampler"] else None
    num_workers = 0 if args.smoke_test else config.NUM_WORKERS
    persist = config.PERSISTENT_WORKERS and num_workers > 0

    train_loader = DataLoader(
        train_ds,
        batch_size=exp_cfg["batch_size"],
        sampler=sampler,
        shuffle=(sampler is None),
        num_workers=num_workers,
        pin_memory=config.PIN_MEMORY,
        persistent_workers=persist,
        drop_last=True,
        worker_init_fn=worker_init_fn if num_workers > 0 else None,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=exp_cfg["batch_size"] * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=config.PIN_MEMORY,
        persistent_workers=persist,
        worker_init_fn=worker_init_fn if num_workers > 0 else None,
    )

    run_dir = config.CHECKPOINTS_DIR / (
        f"{args.exp}_smoke" if args.smoke_test else args.exp
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    best_path = run_dir / "best.pt"
    last_path = run_dir / "last.pt"
    history_path = run_dir / "history.csv"

    max_batches = 2 if args.smoke_test else None
    print(
        f"Running {args.exp} | arch={exp_cfg['arch']} | crops={exp_cfg['use_crops']} | "
        f"dual={exp_cfg['dual_head']} | img={exp_cfg['img_size']} | bs={exp_cfg['batch_size']}x{exp_cfg['grad_accum']}"
    )

    # Stage 1: Frozen-backbone head warmup
    if exp_cfg["warmup_epochs"] > 0 and not (args.resume and last_path.exists()):
        set_backbone_frozen(model, freeze=True)
        warm_opt = build_optimizer(model, backbone_lr=0.0, head_lr=exp_cfg["head_lr"])
        for w_ep in range(1, exp_cfg["warmup_epochs"] + 1):
            t0 = time.time()
            tr_loss = train_one_epoch(
                model,
                None,
                train_loader,
                criterion,
                warm_opt,
                None,
                exp_cfg["grad_accum"],
                f"{args.exp} warmup {w_ep}/{exp_cfg['warmup_epochs']}",
                max_batches,
                freeze_backbone=True,
            )
            print(
                f"  Warmup {w_ep}/{exp_cfg['warmup_epochs']} | train_loss={tr_loss:.4f} | {time.time() - t0:.1f}s"
            )
        set_backbone_frozen(model, freeze=False)
        if ema is not None:
            ema.set(model)

    # Stage 2 / Main fine-tuning
    optimizer = build_optimizer(
        model, backbone_lr=exp_cfg["lr"], head_lr=exp_cfg["head_lr"]
    )
    steps_per_epoch = math.ceil(
        (len(train_loader) if max_batches is None else max_batches)
        / exp_cfg["grad_accum"]
    )
    scheduler = build_cosine_scheduler(
        optimizer, total_steps=steps_per_epoch * exp_cfg["epochs"]
    )

    start_epoch = 1
    best_pr_auc = -1.0
    no_improve = 0
    history = []

    if args.resume and last_path.exists():
        ckpt = torch.load(last_path, map_location=config.DEVICE, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        if ema is not None and ckpt.get("ema_state") is not None:
            ema.module.load_state_dict(ckpt["ema_state"])
            if hasattr(ema, "updates") and "ema_updates" in ckpt:
                ema.updates = ckpt["ema_updates"]
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        start_epoch = ckpt["epoch"] + 1
        best_pr_auc = ckpt["best_pr_auc"]
        no_improve = ckpt["no_improve"]
        if history_path.exists():
            history = pd.read_csv(history_path).to_dict("records")
        print(
            f"Resumed {args.exp} from epoch {start_epoch} (best PR-AUC={best_pr_auc:.5f})"
        )

    for epoch in range(start_epoch, exp_cfg["epochs"] + 1):
        t0 = time.time()
        tr_loss = train_one_epoch(
            model,
            ema,
            train_loader,
            criterion,
            optimizer,
            scheduler,
            exp_cfg["grad_accum"],
            f"{args.exp} ep {epoch}/{exp_cfg['epochs']}",
            max_batches,
        )
        eval_model = ema.module if ema is not None else model
        val_metrics = evaluate_epoch(
            eval_model,
            val_loader,
            criterion,
            venomous_mask_t,
            exp_cfg["dual_head"],
            max_batches,
        )
        elapsed = round(time.time() - t0, 1)

        row = {"epoch": epoch, "train_loss": tr_loss, **val_metrics, "seconds": elapsed}
        history.append(row)
        pd.DataFrame(history).to_csv(history_path, index=False)

        improved = val_metrics["val_pr_auc"] > best_pr_auc
        if improved:
            best_pr_auc = val_metrics["val_pr_auc"]
            no_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "exp_name": args.exp,
                    "exp_cfg": exp_cfg,
                    "mean": mean,
                    "std": std,
                    "model_state": model.state_dict(),
                    "ema_state": ema.module.state_dict() if ema is not None else None,
                    "val_metrics": val_metrics,
                },
                best_path,
            )
        else:
            no_improve += 1

        torch.save(
            {
                "epoch": epoch,
                "best_pr_auc": best_pr_auc,
                "no_improve": no_improve,
                "model_state": model.state_dict(),
                "ema_state": ema.module.state_dict() if ema is not None else None,
                "ema_updates": getattr(ema, "updates", 0) if ema is not None else 0,
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
            },
            last_path,
        )

        marker = " *BEST*" if improved else ""
        print(
            f"Ep {epoch:02d}/{exp_cfg['epochs']:02d} | tr_loss={tr_loss:.4f} | "
            f"val_loss={val_metrics['val_loss']:.4f} | PR-AUC={val_metrics['val_pr_auc']:.4f} | "
            f"ROC-AUC={val_metrics['val_roc_auc']:.4f} | Rec={val_metrics['val_recall']:.4f} | "
            f"Cost/1k={val_metrics['val_cost_per_1k']:.1f} | SpTop1={val_metrics['val_sp_top1']:.4f} | "
            f"{elapsed}s{marker}"
        )

        if no_improve >= config.EARLY_STOP_PATIENCE:
            print(
                f"Early stopping triggered after {config.EARLY_STOP_PATIENCE} epochs without PR-AUC gain."
            )
            break

    manifest = {
        "exp_name": args.exp,
        "exp_cfg": exp_cfg,
        "mean": mean,
        "std": std,
        "best_val_pr_auc": best_pr_auc,
        "epochs_completed": len(history),
        "torch_version": torch.__version__,
    }
    with open(run_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    if args.smoke_test:
        shutil.rmtree(run_dir, ignore_errors=True)
        print(f"Smoke test passed cleanly for {args.exp}.")


if __name__ == "__main__":
    main()
