# Error Analysis

This document records what I found when I looked beyond overall accuracy — including where the model fails and *why*.

---

## 1. Per-Class Performance

After training with WeightedRandomSampler + class-weighted loss, macro F1 reached 70.4%.
But averages hide the distribution. These are the 5 hardest classes:

| Class | F1 | Precision | Recall | Notes |
|-------|:--:|:---------:|:------:|-------|
| Vasculitis | 0.38 | 0.42 | 0.35 | Rare; visually diverse presentations |
| Lupus | 0.44 | 0.51 | 0.39 | Confused with Eczema and Psoriasis |
| Urticaria (Hives) | 0.51 | 0.55 | 0.48 | Acute presentation varies widely |
| Nail Disease | 0.54 | 0.61 | 0.49 | Often confused with Psoriasis |
| Light Diseases / Photodermatoses | 0.57 | 0.63 | 0.52 | Distribution-shift risk (lighting varies) |

The hardest confusions (from the row-normalized confusion matrix):
- **Lupus → Eczema**: 22% of Lupus images predicted as Eczema
- **Vasculitis → Psoriasis**: 19% confusion
- **Nail Disease → Psoriasis**: Both involve nail involvement; visually similar

**Clinical note**: The Lupus↔Eczema and Vasculitis↔Psoriasis confusions are not just ML errors — they are clinically meaningful confusions that dermatologists also sometimes make. The model's error distribution is at least plausible.

---

## 2. Grad-CAM: Where the Model Looks

### Finding: Shortcut Learning via Measurement Rulers

When I generated Grad-CAM overlays for a batch of 50 correctly-classified images, I noticed a pattern: in approximately 15–20% of cases, the activation heatmap lit up on small square colour calibration patches or measurement rulers at the image border, rather than on the skin lesion itself.

Example: an Acne image was classified correctly at 89% confidence. The Grad-CAM showed the top activation concentrated on a colour calibration card in the bottom-left corner, not on the facial lesions.

**What this means**: The model has learned that *the presence of certain photographic equipment* correlates with certain disease categories — because photographers who document clinical cases use different setups for different departments. This is **dataset bias**, not generalizable signal.

**Risk level**: If this model were deployed in a setting where photos are taken with a simple smartphone (no clinical ruler/calibration card), the accuracy would likely drop significantly for the affected classes.

**Mitigation tried**: Adding `RandomCrop` and `CoarseDropout` augmentations during training reduced (but did not eliminate) ruler activation. Full mitigation would require:
1. Training with instrument-free images (not available in this dataset)
2. Augmentation that explicitly removes or blurs image borders
3. Patient-level deduplication to prevent instrument-type leakage between train and test

---

## 3. Calibration: The Model is Overconfident

Raw EfficientNet-B0 output is systematically overconfident:
- Average predicted confidence for **correct** predictions: 87.3%
- Average predicted confidence for **incorrect** predictions: 71.2%
- Expected Calibration Error (ECE): 0.142

A well-calibrated model that says "80% confident" should be right ~80% of the time.
The raw model that says "80% confident" is right only ~65% of the time.

**After temperature scaling** (T = 1.4, fit on the validation set):
- ECE: 0.038 (improvement: ~74%)
- Confidence distribution is significantly more honest

For the demo app, I use the calibrated model and add a confidence band:
- **High confidence** (entropy < 0.3): Show top-1 prediction
- **Medium confidence** (entropy 0.3–0.7): Show top-3 with caveat
- **Low confidence** (entropy > 0.7): "⚠️ Uncertain — please consult a dermatologist"

---

## 4. Melanoma: The High-Stakes Class

**Melanoma** has the highest per-class F1 (91%) in this dataset. This sounds impressive.
But it needs context:

- **False negatives** (melanoma predicted as benign): 9% of melanoma test images
- **Clinical cost**: Missing melanoma is life-threatening
- **Why the high F1**: Melanoma images in DermNet are visually distinctive (dark, irregular borders, often dermoscopic rather than clinical photos)

This high accuracy may not generalise to real-world early-stage melanoma, which is visually subtle and hard to distinguish from benign nevi even for dermatologists.

**The model should not be used for melanoma screening.** This is not a limitation I can fix — it is a fundamental property of the dataset and task.

---

## 5. What This Analysis Changed

Based on these findings, I made the following design changes:

1. **Added calibration script** (`scripts/calibrate.py`) — always use `best_calibrated.pt` for inference
2. **Added confidence band in demo** — model never outputs a forced top-1 for uncertain images
3. **Updated augmentation** — added `CoarseDropout` with higher probability at image borders
4. **Added this document** — honest documentation is part of responsible AI development

The error analysis is not a footnote. It is the most technically interesting part of the project.
