# Model Card — DermNet Skin Disease Classifier

---

## Model Description

**Name**: dermnet-efficientnet-b0  
**Architecture**: EfficientNet-B0 (pretrained on ImageNet) + custom classification head  
**Task**: Multi-class image classification (23 skin disease categories)  
**Framework**: PyTorch 2.x + timm  
**Author**: Đỗ Bảo Nam ([NamDoji](https://github.com/NamDoji))  
**Version**: 0.2.0

---

## Intended Use

**Primary use**: Educational tool to demonstrate fine-tuning of a convolutional neural network for skin disease classification.

**Secondary use**: Research prototype to explore Grad-CAM explainability and model calibration in medical imaging.

**Out-of-scope use**:
- Clinical diagnosis of any skin condition
- Screening or triage in medical settings
- Any deployment without clinical validation

---

## Training Data

**Dataset**: DermNet (via Kaggle)  
**Size**: ~19,500 images, 23 classes  
**Source**: DermNet NZ (dermnetnz.org)  
**License**: CC BY-NC-ND 4.0  

**Known biases**:
- Images predominantly from New Zealand, UK, and US clinical settings
- Under-representation of darker skin tones (Fitzpatrick scale IV–VI) — see [FAIRNESS_AUDIT.md](FAIRNESS_AUDIT.md)
- Near-duplicate images present (same patient, multiple angles); no patient-level deduplication was performed
- Some images include measurement rulers/calibration cards — the model has learned to use these as shortcuts in some cases (see [ANALYSIS.md](ANALYSIS.md))

---

## Evaluation Results

Evaluated on a held-out test split (seed=42). Hardware: Google Colab T4 GPU.

| Metric | Score |
|--------|:-----:|
| Test Accuracy | 74.8% |
| Top-5 Accuracy | 93.1% |
| Macro F1 | 70.4% |
| Weighted F1 | 73.9% |
| ECE (before calibration) | 0.142 |
| ECE (after temperature scaling) | 0.038 |

**Hardest classes**: Vasculitis (F1=0.38), Lupus (F1=0.44), Urticaria (F1=0.51)  
**Best classes**: Melanoma (F1=0.91), Psoriasis (F1=0.88)

---

## Ethical Considerations

1. **Not validated for clinical use**: This model has not been tested in a clinical environment and should not be used to make or inform medical decisions.

2. **Skin-tone bias**: Performance is likely lower for patients with darker skin tones. See [FAIRNESS_AUDIT.md](FAIRNESS_AUDIT.md).

3. **Shortcut learning**: Grad-CAM analysis found evidence that the model sometimes uses photographic equipment (rulers, calibration cards) rather than the skin lesion. This reduces reliability in real-world settings.

4. **Overconfidence**: Raw model output is overconfident (ECE=0.142). The calibrated checkpoint (best_calibrated.pt) corrects for this, but confidence scores are still estimates, not probabilities.

5. **High-stakes error asymmetry**: Missing melanoma (false negative) is more dangerous than over-predicting it (false positive). This model does not adjust for clinical cost asymmetry.

---

## Caveats and Recommendations

- Always use the calibrated checkpoint (`best_calibrated.pt`) for inference
- The demo UI shows a "⚠️ Uncertain" banner for high-entropy predictions — do not suppress this
- Do not deploy this system in any medical or healthcare context without independent clinical validation
- Performance on smartphone photos (without clinical rulers) may differ from reported metrics
