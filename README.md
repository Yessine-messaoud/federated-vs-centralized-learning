# Chest X-ray Classification on CheXpert — Centralized Baseline for a Federated Learning Study

Deep-learning classification of **7 thoracic pathologies** on the [CheXpert](https://stanfordmlgroup.github.io/competitions/chexpert/) chest X-ray dataset with PyTorch.

The project compares **centralized training** with **federated learning**. This repository contains the data-preparation pipeline and the **centralized DenseNet121 baselines** that the federated setup is benchmarked against.

**Pathologies:** Atelectasis · Cardiomegaly · Effusion · Pneumonia · Pneumothorax · Consolidation · Edema

## 📊 Results (centralized, validation set)

| Notebook | Task | Model | Metric | Score |
|---|---|---|---|---|
| `V2_CheXpert_Multilabel_Training.ipynb` | Multi-label, 7 classes | DenseNet121 (ImageNet) | Macro AUROC | **0.744** |
| `V2_OptionA_SingleLabel_DenseNet121.ipynb` | Binary — Effusion | DenseNet121 (ImageNet) | AUROC | **0.806** |

Decision thresholds are tuned per class with Youden's J statistic.

## 🧪 Pipeline

### 1. Data preparation — `V1.ipynb`
- Downloads CheXpert (Kaggle mirror, ~223k training images) with `kagglehub`.
- Cleans labels: missing values → 0, uncertain labels (-1) → positive (U-Ones policy).
- Keeps the 7 target pathologies and removes multi-label images to build a **single-label subset** (96k images).
- Builds a **strictly balanced 50/50 dataset per disease** (same number of positives and "no finding" negatives for each pathology) and exports it to CSV.

### 2. Multi-label training — `V2_CheXpert_Multilabel_Training.ipynb`
- PyTorch `Dataset` / `DataLoader` over the balanced CSVs (27k training images, 256×256).
- Augmentations: random resized crop, horizontal flip, ImageNet normalization.
- DenseNet121 pretrained on ImageNet with a 7-output head.
- `BCEWithLogitsLoss` with per-class `pos_weight`, AdamW, StepLR scheduler.
- Checkpointing (best/last), per-class and macro AUROC, ROC curves, threshold tuning, prediction export, resume and inference helpers, minimal unit tests.

### 3. Single-label training — `V2_OptionA_SingleLabel_DenseNet121.ipynb`
- The same pipeline with a 1-output head for binary classification of a single pathology (Effusion by default; configurable).

## 🛠️ Tech stack

Python · PyTorch · torchvision · scikit-learn · pandas · NumPy · Matplotlib / Seaborn · Jupyter

## ▶️ Reproduce

```bash
pip install torch torchvision scikit-learn pandas pillow matplotlib seaborn kagglehub
```

1. Run `V1.ipynb`. It downloads CheXpert and generates `chexpert_preprocessed_balanced_part1.csv`, `..._part2.csv` and `chexpert_preprocessed_valid.csv`.
2. Run one of the `V2_*` notebooks to train and evaluate.

> **Data:** CheXpert is distributed by Stanford under a research-use agreement, so no images or derived label files are included in this repository. Download the dataset yourself and accept its terms first.

## 🗺️ Next steps

- Federated training (FedAvg) across simulated hospital clients, compared against these centralized baselines
- Comparison of other backbones (ResNet, MobileNetV2)
