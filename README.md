# Breast Cancer Detection — Hybrid CNN-Transformer

Binary classification of histopathology images (benign vs. malignant) using a
hybrid architecture that combines EfficientNet-B3 convolutional feature extraction
with Transformer cross-attention. Trained and evaluated on the public BreakHis dataset.

**Result (to be updated after training):** ~97% accuracy · AUC ~0.99 · target benchmark

---

## Architecture

```
Input Image (224x224x3)
        |
 EfficientNet-B3 backbone (pretrained ImageNet, features_only)
        |
 Multi-scale feature maps [B, C, H, W]
        |
 Flatten spatial dims → patch token sequence [B, N, C]
        |
 Transformer Encoder (4 layers, 8 heads, dim=512)
        |
 [CLS] token aggregation
        |
 Classification Head → Benign / Malignant
```

The key design choice: treating EfficientNet spatial feature maps as patch tokens
feeds the Transformer a rich convolutional prior — local texture invariance from
the CNN, global context from self-attention — without the data-hungry cold start
of a pure ViT.

---

## Dataset — BreakHis

| Property | Value |
|---|---|
| Total images | 7,909 |
| Classes | Benign (2,480) / Malignant (5,429) |
| Magnifications | 40X, 100X, 200X, 400X |
| Image size | 700 × 460 px, RGB |
| Format | PNG |

**Download:**
1. Kaggle: https://www.kaggle.com/datasets/ambarish/breakhis
2. Official UFPR mirror: https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-breakhis/

After downloading, organise as:
```
data/
└── BreaKHis_v1/
    └── histology_slides/
        └── breast/
            ├── benign/
            │   └── SOB/
            │       ├── adenosis/
            │       ├── fibroadenoma/
            │       ├── phyllodes_tumor/
            │       └── tubular_adenoma/
            └── malignant/
                └── SOB/
                    ├── ductal_carcinoma/
                    ├── lobular_carcinoma/
                    ├── mucinous_carcinoma/
                    └── papillary_carcinoma/
```

---

## Installation

```bash
git clone https://github.com/Nerd-coderZero/breast-cancer-detection.git
cd breast-cancer-detection

python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

GPU is required for reasonable training time (~30 min on a T4, ~10 min on an A100).
Google Colab (free tier) works well for this project.

---

## Usage

### Run the notebook (recommended)

```bash
jupyter notebook notebook/breast_cancer_detection.ipynb
```

The notebook is self-contained: it handles data loading, model construction,
training, evaluation, and visualisation in sequence.

### Run standalone scripts

```bash
# Train
python src/train.py --data-dir data/BreaKHis_v1 --magnification 400X --epochs 30

# Evaluate a saved checkpoint
python src/evaluate.py --checkpoint checkpoints/best_model.pth --data-dir data/BreaKHis_v1
```

---

## Project Structure

```
breast-cancer-detection/
├── notebook/
│   └── breast_cancer_detection.ipynb  Main training + evaluation notebook
├── src/
│   ├── model.py      HybridCNNTransformer architecture
│   ├── dataset.py    BreakHis dataset class + train/val split
│   ├── transforms.py MONAI augmentation pipeline
│   ├── train.py      Training loop with early stopping
│   └── evaluate.py   Metrics, confusion matrix, ROC curve
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Results

*To be filled in after training run. Target benchmarks from literature:*

| Metric | Target | Achieved |
|---|---|---|
| Accuracy | > 95% | — |
| AUC | > 0.98 | — |
| Sensitivity | > 95% | — |
| Specificity | > 90% | — |

---

## Design Decisions

**Why EfficientNet-B3 as backbone?**
EfficientNet-B3 offers the best accuracy/parameter tradeoff in the EfficientNet
family for medical imaging tasks. It is available in timm with ImageNet pretrained
weights and supports `features_only=True` for multi-scale feature extraction.

**Why cross-attention instead of a parallel ViT stream?**
A full dual-stream (CNN + ViT) would require 2x the parameters and significantly
more data to avoid overfitting on the 7,909-image BreakHis dataset. Treating CNN
spatial features as Transformer input tokens gives the self-attention mechanism
a convolutional prior, achieving similar global-context benefits at lower model complexity.

**Why MONAI augmentations?**
MONAI's transforms are designed for medical imaging and include clinically meaningful
augmentations like stain normalisation, random elastic deformation, and H&E colour
jitter — beyond what standard torchvision transforms offer.

**Why binary classification instead of 8-class?**
The clinical use case is binary (benign/malignant). 8-class subtype classification
requires substantially more data per class and is a separate, harder problem.
The binary formulation also makes evaluation metrics (sensitivity, specificity, AUC)
directly interpretable in a clinical context.

---

## Author

Kushagra Jaiswal — ML Engineer & Research Lead
- Portfolio: https://nerd-coderzero.github.io
- GitHub: https://github.com/Nerd-coderZero
