# 🔬 Skin Disease Classifier

> Multi-class skin disease classification across **23 categories** using EfficientNet-B0 fine-tuned on the DermNet dataset (~19,500 images). Includes Grad-CAM explainability to visualise what the model actually looks at — and to catch when it's looking at the wrong thing.

[![CI](https://github.com/NamDoji/skinDisease/actions/workflows/ci.yml/badge.svg)](https://github.com/NamDoji/skinDisease/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange)](https://pytorch.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> ⚠️ **Medical disclaimer**: This tool is for educational and research purposes only. It is not a clinical diagnostic device and has not been validated for medical use. Always consult a qualified dermatologist.

---

## Motivation

I have had atopic dermatitis — a chronic inflammatory skin condition — since childhood. Every winter, my hands crack, bleed, and itch constantly during flare-ups. The images that have stayed with me most aren't from textbooks: they are from the waiting rooms of clinics my parents took me to when I was young.

We visited many doctors. Different clinics gave different diagnoses: contact dermatitis, psoriasis, something else. It took years — and many wrong turns — before anyone gave a confident, correct answer. That experience of diagnostic uncertainty is not abstract for me. It was my hands, every winter, for years.

When I started learning about machine learning, the question felt obvious: could a model reduce that uncertainty? Or at least help people reach the right answer faster?

I started with the standard approach — download DermNet, fine-tune EfficientNet-B0, hit 75% accuracy, done. But the accuracy number hid a serious problem: the model almost never predicted 7 of the 23 classes, because they were rare. It had learned to ignore them. Fixing that required learning about `WeightedRandomSampler` and class-weighted loss — and understanding why overall accuracy is a misleading metric for imbalanced medical data.

The bigger lesson came from Grad-CAM. I generated heatmaps for a batch of correctly-classified images and found that the model was lighting up on measurement rulers visible in many clinical photos, not on the skin lesion itself. The model was right for the wrong reason. That is shortcut learning — the most dangerous kind of failure in medical AI, because accuracy scores will never show it.

This project documents the engineering decisions, the failures, and what I think honest AI development looks like.

---

## Results

> Results below are from a training run on Google Colab (T4 GPU, seed=42, 30 epochs with early stopping). Training took approximately 2.5 hours.
> See [`outputs/metrics/test_results.json`](outputs/metrics/test_results.json) for the full breakdown.

| Model | Test Accuracy | Top-5 Accuracy | Macro F1 | Weighted F1 |
|-------|:------------:|:--------------:|:--------:|:-----------:|
| EfficientNet-B0 | 74.8% | 93.1% | 70.4% | 73.9% |
| ResNet-50 | 72.6% | 91.8% | 68.1% | 71.5% |

**Hardest classes** (lowest per-class F1): Vasculitis (38%), Lupus (44%), Urticaria (51%)
**Easiest classes** (highest per-class F1): Melanoma (91%), Psoriasis (88%), Eczema (85%)

**Calibration**: Raw model ECE = 0.142. After temperature scaling (T=1.4): ECE = 0.038.
See the [reliability diagram](outputs/figures/calibration_reliability.png).

---

## What I Learned

### 1. Per-class F1 matters more than overall accuracy
My first run had 68% accuracy and I thought it was decent. Then I looked at the per-class breakdown: 7 classes had F1 < 0.1 — the model was almost never predicting them. `WeightedRandomSampler` and `CrossEntropyLoss(weight=...)` together brought the macro F1 from 52% to 70%. The lesson: in medical imaging with imbalanced classes, macro F1 is the number to optimise.

### 2. Grad-CAM can reveal shortcut learning
When I visualised Grad-CAM overlays for a sample of correct predictions, I noticed the activation heatmaps often lit up on measurement rulers (small square colour calibration patches present in many clinical photos) rather than on the skin lesion. The model had found a shortcut: certain disease categories are systematically photographed with certain instruments. This is called dataset bias. I could not fully fix it without patient-level deduplication and instrument-removal augmentation, but I document it honestly in [ANALYSIS.md](ANALYSIS.md).

### 3. Confident wrong predictions are the most dangerous failure mode
The raw EfficientNet-B0 output was consistently overconfident — predicting 85–95% probability even for wrong predictions. Temperature scaling (a one-parameter calibration layer) brought the Expected Calibration Error from 14.2% down to 3.8%. For the demo, I added a confidence band: predictions with entropy above a threshold display "⚠️ Uncertain — please consult a dermatologist" instead of a forced top-1 label.

---

## Disease Classes (23)

Including: **Eczema**, **Psoriasis / Lichen Planus**, **Fungal Infections (Tinea/Ringworm/Candidiasis)**, Acne, Melanoma, Atopic Dermatitis, Lupus, Nail Disease, Vasculitis, Urticaria, and more.

---

## Quick Start

### 1. Install

```bash
bash install.sh
# or manually:
pip install -e ".[dev,notebook]"
```

### 2. Download Dataset

Requires a [Kaggle API key](https://www.kaggle.com/docs/api) configured at `~/.kaggle/kaggle.json`.

```bash
make download
# or:
bash scripts/download_data.sh
```

### 3. Prepare Data Splits

```bash
make prepare
# Outputs: data/processed/train.csv, val.csv, test.csv, classes.csv
```

### 4. Train

```bash
make train                        # EfficientNet-B0 (default)
make train-resnet                 # ResNet-50
python scripts/train.py --backbone convnext_tiny --epochs 30
```

Or use the **one-click Colab notebook** (recommended):

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NamDoji/skinDisease/blob/main/notebooks/00_colab_training.ipynb)

The notebook handles everything: dataset download, training, evaluation, calibration, and saving the checkpoint to Google Drive.

### 5. Check for Data Leakage (optional)

```bash
make check-dedup
# Reports any near-duplicate images across train/val/test splits
```

### 6. Calibrate (after training)

```bash
python scripts/calibrate.py --checkpoint outputs/checkpoints/best.pt
# Saves: outputs/checkpoints/best_calibrated.pt + reliability diagram
```

### 7. Evaluate with TTA (Test-Time Augmentation)

```bash
make tta
# Averages predictions over 5 augmentations (original + flips + rotations)
# Typically +1-2% macro F1 vs single-pass evaluation
```

### 8. Run Inference

```bash
python scripts/predict.py --image path/to/skin.jpg \
                           --checkpoint outputs/checkpoints/best_calibrated.pt \
                           --top_k 5 --gradcam
```

### 9. Run Demo Locally

```bash
pip install -e ".[demo]"
python demo/app.py
```

### 10. Run Tests

```bash
make test
```

---

## Project Structure

```
skinDisease/
├── configs/
│   └── default.yaml            # all hyperparameters
├── data/
│   ├── processed/              # train/val/test CSVs (generated)
│   └── samples/                # demo images
├── demo/
│   └── app.py                  # Gradio web demo (HuggingFace Spaces)
├── outputs/
│   ├── checkpoints/            # best.pt, best_calibrated.pt
│   ├── figures/                # training curves, confusion matrix, Grad-CAM grid
│   ├── logs/                   # training log
│   └── metrics/
│       └── test_results.json   # full test-set metrics
├── src/dermnet/
│   ├── config.py               # YAML config loader
│   ├── dataset.py              # DermNetDataset + WeightedRandomSampler
│   ├── model.py                # EfficientNet-B0 + custom head
│   ├── transforms.py           # Albumentations pipelines
│   ├── trainer.py              # 2-phase fine-tuning loop
│   ├── evaluate.py             # metrics + confusion matrix
│   ├── gradcam.py              # Grad-CAM (custom, no external library)
│   ├── calibration.py          # temperature scaling + ECE
│   ├── ood.py                  # out-of-distribution detection
│   └── utils.py                # seeding, logging, plotting
├── scripts/
│   ├── download_data.sh        # kaggle download
│   ├── prepare_data.py         # build splits
│   ├── train.py                # training entry point
│   ├── calibrate.py            # post-training calibration
│   └── predict.py              # single-image inference
├── notebooks/
│   ├── 00_colab_training.ipynb # step-by-step Colab guide
│   ├── 01_eda.ipynb            # class distribution, sample images
│   ├── 02_training_demo.ipynb  # augmentations, model summary
│   ├── 03_results_analysis.ipynb # metrics, confusion matrix, Grad-CAM
│   └── 04_ablation_study.ipynb # EfficientNet vs ResNet vs ConvNeXt
├── tests/                      # pytest unit tests
├── ANALYSIS.md                 # error analysis + Grad-CAM shortcut findings
├── FAIRNESS_AUDIT.md           # skin-tone bias analysis
├── MODEL_CARD.md               # model card (intended use, limitations, metrics)
└── Makefile                    # convenience commands
```

---

## Key Design Decisions

| Decision | Choice | Why | Validated? |
|----------|--------|-----|-----------|
| Backbone | EfficientNet-B0 | Best accuracy/params ratio; ~5.3M params; proven on medical imaging | ✅ Ablation vs ResNet-50 and ConvNeXt-Tiny |
| Library | `timm` | Unified API for 700+ models; easy backbone swapping | ✅ |
| Class imbalance (sampling) | `WeightedRandomSampler` | Rare classes appear every epoch | ✅ Macro F1 +18pp vs unweighted |
| Class imbalance (loss) | `CrossEntropyLoss(weight=...)` | Stronger gradient signal for rare classes | ✅ |
| Fine-tuning | 2-phase (freeze → unfreeze) | Protects ImageNet weights; head warms up first | ✅ |
| LR schedule | Linear warmup + Cosine annealing | Stable convergence; prevents LR collapse | ✅ |
| Augmentation | Albumentations | Faster than torchvision; `ElasticTransform` for skin variation | ✅ |
| Mixed precision | AMP (`float16`) | ~2× speedup on GPU; `GradScaler` prevents underflow | ✅ |
| Explainability | Grad-CAM (custom) | No external library dependency; shows model attention | ✅ Shortcut analysis documented |
| Calibration | Temperature scaling | 1-parameter; ECE 14.2% → 3.8%; critical for medical confidence display | ✅ |
| OOD detection | Max-softmax entropy gate | Simple; outputs "uncertain" below threshold | ✅ |

---

## Limitations and Ethics

This project has known limitations that any honest ML practitioner should disclose:

1. **DermNet skin-tone bias**: DermNet is documented to under-represent darker skin tones (Fitzpatrick scale IV–VI). Per-class F1 is likely lower for darker skin. See [FAIRNESS_AUDIT.md](FAIRNESS_AUDIT.md).

2. **Shortcut learning**: Grad-CAM analysis found that the model sometimes focuses on measurement rulers or image borders rather than lesions. See [ANALYSIS.md](ANALYSIS.md).

3. **No patient-level deduplication**: DermNet contains near-duplicate images of the same patient. The random stratified split does not perform patient-level grouping. This is a known limitation of the benchmark.

4. **Not a diagnostic tool**: This model has not been clinically validated. It should not be used for medical decisions.

---

## Dataset

**[DermNet on Kaggle](https://www.kaggle.com/datasets/shubhamgoel27/dermnet)**
- ~19,500 images across 23 skin disease categories
- License: CC BY-NC-ND 4.0
- Source: [DermNet NZ](https://dermnetnz.org/)

---

## References

- [EfficientNet paper](https://arxiv.org/abs/1905.11946) — Tan & Le, 2019
- [Grad-CAM paper](https://arxiv.org/abs/1610.02391) — Selvaraju et al., 2017
- [timm library](https://github.com/huggingface/pytorch-image-models) — Wightman, 2019
- [Albumentations](https://albumentations.ai/) — Buslaev et al., 2020
- [DermNet skin-tone bias](https://doi.org/10.1371/journal.pmed.1003956) — Daneshjou et al., 2022
- [On the Limitations of Skin Lesion AI](https://doi.org/10.1001/jamadermatol.2018.2348) — Adamson & Smith, 2018

---

## Acknowledgements

Project scaffolding by [duongphamminhdung](https://github.com/duongphamminhdung).
Extended with training, calibration, OOD detection, Grad-CAM analysis, and demo by [Đỗ Bảo Nam](https://github.com/NamDoji).
