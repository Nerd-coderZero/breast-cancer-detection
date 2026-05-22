"""
BreakHis dataset loading and augmentation pipeline.

BreakHis directory layout expected on disk:
    <root>/
        benign/
            SOB/
                <tumor_type>/
                    <slide_id>/
                        40X/  100X/  200X/  400X/
                            *.png
        malignant/
            SOB/
                <tumor_type>/
                    <slide_id>/
                        40X/  100X/  200X/  400X/
                            *.png

Labels:  benign -> 0,  malignant -> 1
"""

import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset
import torchvision.transforms as T


# BreakHis per-channel mean and std computed on the full dataset
BREAKHIS_MEAN = [0.7862, 0.6261, 0.7654]
BREAKHIS_STD  = [0.1087, 0.1322, 0.0910]

VALID_MAGNIFICATIONS = {"40X", "100X", "200X", "400X"}
CLASS_NAMES = ["benign", "malignant"]


def collect_image_paths(
    data_root: str,
    magnification: Optional[str] = None,
) -> Tuple[List[str], List[int]]:
    """
    Walk the BreakHis directory tree and collect (path, label) pairs.

    Args:
        data_root: Root directory containing benign/ and malignant/ subdirs.
        magnification: One of "40X", "100X", "200X", "400X", or None to include
                       all magnifications.
    Returns:
        paths: List of absolute image file paths.
        labels: Parallel list of integer labels (0=benign, 1=malignant).
    Raises:
        FileNotFoundError: If data_root does not exist.
        ValueError: If magnification is not a recognised value.
    """
    root = Path(data_root)
    if not root.exists():
        raise FileNotFoundError(f"data_root not found: {root}")

    if magnification is not None and magnification not in VALID_MAGNIFICATIONS:
        raise ValueError(
            f"Invalid magnification '{magnification}'. "
            f"Choose from {sorted(VALID_MAGNIFICATIONS)} or None for all."
        )

    paths: List[str] = []
    labels: List[int] = []

    for label_idx, class_name in enumerate(CLASS_NAMES):
        class_dir = root / class_name
        if not class_dir.exists():
            continue

        for img_path in class_dir.rglob("*.png"):
            # Filter by magnification folder name if requested
            if magnification is not None:
                if img_path.parent.name != magnification:
                    continue
            paths.append(str(img_path))
            labels.append(label_idx)

    return paths, labels


def stratified_split(
    paths: List[str],
    labels: List[int],
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[
    Tuple[List[str], List[int]],
    Tuple[List[str], List[int]],
    Tuple[List[str], List[int]],
]:
    """
    Stratified train / val / test split preserving class proportions.

    Args:
        paths: List of image file paths.
        labels: Parallel list of integer labels.
        val_ratio: Fraction of data to allocate to validation.
        test_ratio: Fraction of data to allocate to test.
        seed: Random seed for reproducibility.
    Returns:
        Three (paths, labels) tuples: (train, val, test).
    """
    rng = random.Random(seed)

    # Separate indices by class
    class_indices: Dict[int, List[int]] = {}
    for idx, label in enumerate(labels):
        class_indices.setdefault(label, []).append(idx)

    train_idx, val_idx, test_idx = [], [], []

    for label, indices in class_indices.items():
        shuffled = indices[:]
        rng.shuffle(shuffled)

        n = len(shuffled)
        n_test = max(1, int(n * test_ratio))
        n_val  = max(1, int(n * val_ratio))

        test_idx  += shuffled[:n_test]
        val_idx   += shuffled[n_test : n_test + n_val]
        train_idx += shuffled[n_test + n_val :]

    def _subset(idx_list):
        p = [paths[i]  for i in idx_list]
        l = [labels[i] for i in idx_list]
        return p, l

    return _subset(train_idx), _subset(val_idx), _subset(test_idx)


def compute_class_weights(labels: List[int], num_classes: int = 2) -> torch.Tensor:
    """
    Compute inverse-frequency class weights for CrossEntropyLoss.

    With BreakHis the malignant class is ~2.2x more frequent than benign.
    Inverse-frequency weighting gives benign a proportionally higher loss
    contribution to prevent the model from ignoring the minority class.

    Args:
        labels: Training set labels.
        num_classes: Number of classes.
    Returns:
        Float tensor of shape (num_classes,) ready to pass to nn.CrossEntropyLoss.
    """
    counts = np.bincount(labels, minlength=num_classes).astype(float)
    weights = 1.0 / (counts + 1e-6)
    weights = weights / weights.sum() * num_classes
    return torch.tensor(weights, dtype=torch.float32)


def build_transforms(split: str, img_size: int = 224) -> T.Compose:
    """
    Return a torchvision transform pipeline for the requested split.

    Training pipeline applies heavy spatial and colour augmentation to
    counteract overfitting on the ~7,000-image BreakHis dataset.
    Validation and test pipelines apply only deterministic resizing and
    normalisation so metrics are reproducible.

    Args:
        split: One of "train", "val", "test".
        img_size: Resize target (both sides).
    Returns:
        A composed torchvision transform.
    """
    normalize = T.Normalize(mean=BREAKHIS_MEAN, std=BREAKHIS_STD)

    if split == "train":
        return T.Compose([
            T.Resize((img_size + 32, img_size + 32)),
            T.RandomCrop(img_size),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomVerticalFlip(p=0.5),
            T.RandomRotation(degrees=15),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05),
            T.ToTensor(),
            normalize,
            T.RandomErasing(p=0.2, scale=(0.02, 0.15)),
        ])
    else:
        return T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            normalize,
        ])


class BreakHisDataset(Dataset):
    """
    PyTorch Dataset for the BreakHis histopathology image collection.

    Each item is a (image_tensor, label) pair. The image tensor is a
    (3, img_size, img_size) float32 tensor normalised to BreakHis statistics.

    Example:
        paths, labels = collect_image_paths("/data/BreaKHis_v1", magnification="40X")
        (train_p, train_l), (val_p, val_l), _ = stratified_split(paths, labels)
        train_ds = BreakHisDataset(train_p, train_l, split="train")
        loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=4)
    """

    def __init__(
        self,
        paths: List[str],
        labels: List[int],
        split: str = "train",
        img_size: int = 224,
        transform: Optional[T.Compose] = None,
    ):
        """
        Args:
            paths: List of absolute image file paths.
            labels: Parallel list of integer class labels.
            split: "train", "val", or "test" — controls which augmentation pipeline is used
                   unless a custom transform is passed.
            img_size: Resize target used when building the default transform pipeline.
            transform: Optional custom transform. Overrides split-based default if provided.
        """
        if len(paths) != len(labels):
            raise ValueError(
                f"paths and labels must have equal length ({len(paths)} vs {len(labels)})"
            )

        self.paths = paths
        self.labels = labels
        self.transform = transform if transform is not None else build_transforms(split, img_size)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img = Image.open(self.paths[idx]).convert("RGB")
        img = self.transform(img)
        return img, self.labels[idx]

    def class_counts(self) -> Dict[str, int]:
        """Return per-class sample counts (useful for logging)."""
        counts = {}
        for name, idx in zip(CLASS_NAMES, range(len(CLASS_NAMES))):
            counts[name] = sum(1 for l in self.labels if l == idx)
        return counts
