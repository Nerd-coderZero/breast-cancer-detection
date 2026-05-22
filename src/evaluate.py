"""
Standalone evaluation script for a trained HybridCNNTransformer checkpoint.

Computes and saves:
    - Accuracy, AUC, sensitivity, specificity, F1
    - Confusion matrix heatmap  (results/confusion_matrix.png)
    - ROC curve                 (results/roc_curve.png)
    - Full metrics JSON         (results/metrics.json)

Usage:
    python src/evaluate.py \
        --data-dir /data/BreaKHis_v1 \
        --checkpoint checkpoints/best_model.pth \
        --split test

    # Evaluate on a specific magnification
    python src/evaluate.py \
        --data-dir /data/BreaKHis_v1 \
        --checkpoint checkpoints/best_model.pth \
        --magnification 40X
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import (
    BreakHisDataset,
    CLASS_NAMES,
    collect_image_paths,
    stratified_split,
)
from model import HybridCNNTransformer, build_model


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def run_inference(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Run forward pass over a DataLoader and collect predictions.

    Args:
        model: Trained HybridCNNTransformer (eval mode).
        loader: DataLoader for the split to evaluate.
        device: Computation device.
    Returns:
        labels: Ground-truth integer labels  (N,)
        preds:  Predicted class indices      (N,)
        probs:  Malignant class probability  (N,) — used for AUC / ROC
    """
    model.eval()
    all_labels, all_preds, all_probs = [], [], []

    with torch.no_grad():
        for imgs, labels in tqdm(loader, desc="Inference", leave=False, dynamic_ncols=True):
            imgs = imgs.to(device, non_blocking=True)

            logits = model(imgs)
            probs  = torch.softmax(logits, dim=1)[:, 1]
            preds  = logits.argmax(dim=1)

            all_labels.extend(labels.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())
            all_probs.extend(probs.cpu().tolist())

    return (
        np.array(all_labels),
        np.array(all_preds),
        np.array(all_probs),
    )


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(
    labels: np.ndarray,
    preds: np.ndarray,
    probs: np.ndarray,
) -> Dict[str, float]:
    """
    Compute classification metrics for binary histopathology evaluation.

    Sensitivity (recall for malignant class) and specificity (recall for benign
    class) are the primary clinical metrics — sensitivity matters more because
    a missed malignant case is far more harmful than a false positive.

    Args:
        labels: Ground-truth labels (0=benign, 1=malignant).
        preds:  Predicted class indices.
        probs:  Malignant class probabilities (for AUC).
    Returns:
        Dict with: accuracy, auc, f1, sensitivity, specificity, tp, fp, tn, fn.
    """
    cm = confusion_matrix(labels, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    sensitivity = tp / (tp + fn + 1e-8)    # true positive rate (malignant recall)
    specificity = tn / (tn + fp + 1e-8)    # true negative rate (benign recall)

    return {
        "accuracy":    float(accuracy_score(labels, preds)),
        "auc":         float(roc_auc_score(labels, probs)),
        "f1":          float(f1_score(labels, preds)),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "n_benign":    int((labels == 0).sum()),
        "n_malignant": int((labels == 1).sum()),
    }


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_confusion_matrix(
    labels: np.ndarray,
    preds: np.ndarray,
    save_path: str,
) -> None:
    """
    Save a normalised confusion matrix heatmap.

    Args:
        labels: Ground-truth labels.
        preds: Predicted labels.
        save_path: Output PNG file path.
    """
    cm = confusion_matrix(labels, preds, labels=[0, 1])
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(CLASS_NAMES)
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion Matrix (row-normalised)")

    for i in range(2):
        for j in range(2):
            colour = "white" if cm_norm[i, j] > 0.65 else "black"
            ax.text(j, i, f"{cm[i,j]}\n({cm_norm[i,j]:.2%})",
                    ha="center", va="center", color=colour, fontsize=10)

    fig.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Confusion matrix saved to {save_path}")


def plot_roc_curve(
    labels: np.ndarray,
    probs: np.ndarray,
    auc: float,
    save_path: str,
) -> None:
    """
    Save an ROC curve plot.

    Args:
        labels: Ground-truth labels.
        probs: Malignant class probabilities.
        auc: Pre-computed AUC value (avoids recalculating).
        save_path: Output PNG file path.
    """
    fpr, tpr, _ = roc_curve(labels, probs)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, lw=2, label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1, label="Random")
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title("ROC Curve — Benign vs Malignant")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"ROC curve saved to {save_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def evaluate(args: argparse.Namespace) -> None:
    device = torch.device(
        "cuda" if torch.cuda.is_available() else
        "mps"  if torch.backends.mps.is_available() else
        "cpu"
    )
    print(f"Device: {device}")

    # ------------------------------------------------------------------
    # Load checkpoint
    # ------------------------------------------------------------------
    ckpt = torch.load(args.checkpoint, map_location=device)
    cfg  = ckpt.get("cfg", {})
    model = build_model(cfg, pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state"])
    print(f"Loaded checkpoint: {args.checkpoint}  (trained epoch {ckpt.get('epoch', '?')})")

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    paths, labels = collect_image_paths(args.data_dir, magnification=args.magnification)
    (_, _), (val_p, val_l), (test_p, test_l) = stratified_split(
        paths, labels,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )

    if args.split == "test":
        eval_paths, eval_labels = test_p, test_l
    else:
        eval_paths, eval_labels = val_p, val_l

    print(f"Evaluating on {args.split} split: {len(eval_paths)} images")

    ds = BreakHisDataset(eval_paths, eval_labels, split="test", img_size=args.img_size)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    # ------------------------------------------------------------------
    # Inference + metrics
    # ------------------------------------------------------------------
    label_arr, pred_arr, prob_arr = run_inference(model, loader, device)
    metrics = compute_metrics(label_arr, pred_arr, prob_arr)

    print("\n--- Evaluation Results ---")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k:<14}: {v:.4f}")
        else:
            print(f"  {k:<14}: {v}")

    # ------------------------------------------------------------------
    # Save outputs
    # ------------------------------------------------------------------
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics["split"]        = args.split
    metrics["magnification"] = args.magnification or "all"
    metrics["checkpoint"]   = str(args.checkpoint)

    metrics_path = out_dir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nMetrics saved to {metrics_path}")

    plot_confusion_matrix(label_arr, pred_arr, str(out_dir / "confusion_matrix.png"))
    plot_roc_curve(label_arr, prob_arr, metrics["auc"], str(out_dir / "roc_curve.png"))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Evaluate a trained HybridCNNTransformer checkpoint on BreakHis",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    p.add_argument("--data-dir",      required=True, help="Root of BreakHis dataset")
    p.add_argument("--checkpoint",    required=True, help="Path to .pth checkpoint file")
    p.add_argument("--split",         default="test", choices=["val", "test"])
    p.add_argument("--magnification", default=None,  choices=["40X", "100X", "200X", "400X"])
    p.add_argument("--img-size",      type=int,   default=224)
    p.add_argument("--batch-size",    type=int,   default=32)
    p.add_argument("--val-ratio",     type=float, default=0.15)
    p.add_argument("--test-ratio",    type=float, default=0.15)
    p.add_argument("--seed",          type=int,   default=42)
    p.add_argument("--num-workers",   type=int,   default=4)
    p.add_argument("--output-dir",    default="results", help="Where to save plots and metrics JSON")

    return p


if __name__ == "__main__":
    parser = build_parser()
    args   = parser.parse_args()
    evaluate(args)
