"""
Training script for HybridCNNTransformer breast cancer detection.

Usage examples:
    # Train on all magnifications, default hyperparameters
    python src/train.py --data-dir /data/BreaKHis_v1

    # Train on 40X only, custom batch size and epochs
    python src/train.py --data-dir /data/BreaKHis_v1 --magnification 40X \
        --epochs 40 --batch-size 16 --lr 2e-4

    # Resume from a checkpoint
    python src/train.py --data-dir /data/BreaKHis_v1 --resume checkpoints/best_model.pth
"""

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from dataset import (
    BreakHisDataset,
    collect_image_paths,
    compute_class_weights,
    stratified_split,
)
from model import HybridCNNTransformer, build_model, param_groups


# ---------------------------------------------------------------------------
# Scheduler
# ---------------------------------------------------------------------------

def build_scheduler(optimizer: torch.optim.Optimizer, warmup_steps: int, total_steps: int):
    """
    Linear warmup followed by cosine annealing decay.

    Args:
        optimizer: The AdamW optimiser to wrap.
        warmup_steps: Number of gradient steps over which LR ramps from 0 to base LR.
        total_steps: Total gradient steps for the full training run.
    Returns:
        A torch.optim.lr_scheduler.LambdaLR instance.
    """
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step) / max(1, warmup_steps)
        progress = float(step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ---------------------------------------------------------------------------
# Single epoch
# ---------------------------------------------------------------------------

def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    scheduler,
    device: torch.device,
    split: str,
) -> Dict[str, float]:
    """
    Run one full pass over the dataset.

    Args:
        model: The HybridCNNTransformer.
        loader: DataLoader for the current split.
        criterion: Loss function (CrossEntropyLoss with class weights).
        optimizer: Pass None for val/test splits (disables gradient updates).
        scheduler: LR scheduler stepped after each batch during training.
        device: Computation device.
        split: "train", "val", or "test" — controls grad context and tqdm label.
    Returns:
        Dict with keys: loss, accuracy, auc.
    """
    training = split == "train"
    model.train(training)

    total_loss = 0.0
    correct = 0
    total = 0
    all_probs: list = []
    all_labels: list = []

    with torch.set_grad_enabled(training):
        bar = tqdm(loader, desc=f"{split:>5}", leave=False, dynamic_ncols=True)
        for imgs, labels in bar:
            imgs   = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            logits = model(imgs)
            loss   = criterion(logits, labels)

            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()

            probs = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
            preds = logits.argmax(dim=1)

            total_loss += loss.item() * labels.size(0)
            correct    += (preds == labels).sum().item()
            total      += labels.size(0)
            all_probs.extend(probs.tolist())
            all_labels.extend(labels.cpu().tolist())

            bar.set_postfix(loss=f"{loss.item():.4f}")

    avg_loss = total_loss / total
    accuracy = correct / total

    try:
        auc = roc_auc_score(all_labels, all_probs)
    except ValueError:
        auc = float("nan")

    return {"loss": avg_loss, "accuracy": accuracy, "auc": auc}


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def train(args: argparse.Namespace) -> None:
    device = torch.device(
        "cuda" if torch.cuda.is_available() else
        "mps"  if torch.backends.mps.is_available() else
        "cpu"
    )
    print(f"Device: {device}")

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    paths, labels = collect_image_paths(args.data_dir, magnification=args.magnification)
    print(f"Total images: {len(paths)}  (magnification={args.magnification or 'all'})")

    (train_p, train_l), (val_p, val_l), (test_p, test_l) = stratified_split(
        paths, labels, val_ratio=args.val_ratio, test_ratio=args.test_ratio, seed=args.seed
    )
    print(f"Split: train={len(train_p)}  val={len(val_p)}  test={len(test_p)}")

    train_ds = BreakHisDataset(train_p, train_l, split="train",  img_size=args.img_size)
    val_ds   = BreakHisDataset(val_p,   val_l,   split="val",    img_size=args.img_size)

    loader_kwargs = dict(num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,  **loader_kwargs)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, **loader_kwargs)

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    cfg = {
        "transformer_dim": args.transformer_dim,
        "num_heads":        args.num_heads,
        "num_layers":       args.num_layers,
        "mlp_ratio":        args.mlp_ratio,
        "dropout":          args.dropout,
        "num_classes":      2,
    }
    model = build_model(cfg, pretrained=not args.no_pretrain).to(device)

    # ------------------------------------------------------------------
    # Loss — class-weighted + label smoothing
    # ------------------------------------------------------------------
    class_weights = compute_class_weights(train_l).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)

    # ------------------------------------------------------------------
    # Optimiser — separate LRs for backbone vs head
    # ------------------------------------------------------------------
    groups    = param_groups(model, base_lr=args.lr, backbone_lr_scale=args.backbone_lr_scale)
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)

    total_steps  = len(train_loader) * args.epochs
    warmup_steps = len(train_loader) * args.warmup_epochs
    scheduler    = build_scheduler(optimizer, warmup_steps, total_steps)

    # ------------------------------------------------------------------
    # Optional checkpoint resume
    # ------------------------------------------------------------------
    start_epoch   = 0
    best_val_auc  = 0.0

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        start_epoch  = ckpt["epoch"] + 1
        best_val_auc = ckpt.get("val_auc", 0.0)
        print(f"Resumed from epoch {start_epoch} (best val AUC={best_val_auc:.4f})")

    # ------------------------------------------------------------------
    # Output dirs
    # ------------------------------------------------------------------
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    history = []
    patience_counter = 0

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()

        train_metrics = run_epoch(
            model, train_loader, criterion, optimizer, scheduler, device, "train"
        )
        val_metrics = run_epoch(
            model, val_loader, criterion, None, None, device, "val"
        )

        elapsed = time.time() - t0
        current_lr = scheduler.get_last_lr()[-1]

        print(
            f"Epoch {epoch+1:03d}/{args.epochs} | "
            f"train loss={train_metrics['loss']:.4f} acc={train_metrics['accuracy']:.4f} auc={train_metrics['auc']:.4f} | "
            f"val   loss={val_metrics['loss']:.4f}   acc={val_metrics['accuracy']:.4f}   auc={val_metrics['auc']:.4f} | "
            f"lr={current_lr:.2e}  {elapsed:.0f}s"
        )

        history.append({"epoch": epoch + 1, "train": train_metrics, "val": val_metrics})

        # Save best checkpoint (monitored on val AUC)
        if val_metrics["auc"] > best_val_auc:
            best_val_auc = val_metrics["auc"]
            patience_counter = 0
            torch.save(
                {
                    "epoch":           epoch,
                    "model_state":     model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "val_auc":         best_val_auc,
                    "cfg":             cfg,
                    "args":            vars(args),
                },
                ckpt_dir / "best_model.pth",
            )
            print(f"  Saved best checkpoint (val AUC={best_val_auc:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"Early stopping triggered (no improvement for {args.patience} epochs).")
                break

    # ------------------------------------------------------------------
    # Save training history
    # ------------------------------------------------------------------
    history_path = ckpt_dir / "history.json"
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"Training history saved to {history_path}")
    print(f"Best validation AUC: {best_val_auc:.4f}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Train HybridCNNTransformer on BreakHis histopathology dataset",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Data
    data = p.add_argument_group("Data")
    data.add_argument("--data-dir",      required=True,  help="Root of BreakHis dataset (contains benign/ and malignant/)")
    data.add_argument("--magnification", default=None,   choices=["40X", "100X", "200X", "400X", None], help="Restrict to one magnification (default: all)")
    data.add_argument("--img-size",      type=int, default=224)
    data.add_argument("--val-ratio",     type=float, default=0.15)
    data.add_argument("--test-ratio",    type=float, default=0.15)
    data.add_argument("--seed",          type=int,   default=42)
    data.add_argument("--num-workers",   type=int,   default=4)

    # Training
    train = p.add_argument_group("Training")
    train.add_argument("--epochs",            type=int,   default=30)
    train.add_argument("--batch-size",        type=int,   default=32)
    train.add_argument("--lr",                type=float, default=3e-4)
    train.add_argument("--backbone-lr-scale", type=float, default=0.1,  help="Backbone LR = lr * backbone_lr_scale")
    train.add_argument("--weight-decay",      type=float, default=1e-4)
    train.add_argument("--label-smoothing",   type=float, default=0.05)
    train.add_argument("--warmup-epochs",     type=int,   default=2,    help="Epochs for linear LR warmup")
    train.add_argument("--patience",          type=int,   default=7,    help="Early stopping patience (epochs)")

    # Model
    arch = p.add_argument_group("Architecture")
    arch.add_argument("--transformer-dim", type=int,   default=512)
    arch.add_argument("--num-heads",       type=int,   default=8)
    arch.add_argument("--num-layers",      type=int,   default=4)
    arch.add_argument("--mlp-ratio",       type=float, default=4.0)
    arch.add_argument("--dropout",         type=float, default=0.1)
    arch.add_argument("--no-pretrain",     action="store_true", help="Skip ImageNet pretrained weights for backbone")

    # Misc
    misc = p.add_argument_group("Misc")
    misc.add_argument("--checkpoint-dir", default="checkpoints")
    misc.add_argument("--resume",         default=None, help="Path to checkpoint to resume from")

    return p


if __name__ == "__main__":
    parser = build_parser()
    args   = parser.parse_args()
    train(args)
