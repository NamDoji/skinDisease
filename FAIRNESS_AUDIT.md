# Fairness Audit: Skin-Tone Bias in DermNet

This document records a preliminary audit of skin-tone bias in the DermNet training data and model predictions.

---

## Background

Medical AI for dermatology has a documented skin-tone bias problem. DermNet, the dataset used in this project, is predominantly sourced from clinical institutions in New Zealand, the UK, and the US — regions where patient populations skew toward lighter skin tones.

Key references:
- Daneshjou et al. (2022) — *Disparities in Dermatology AI Performance on a Diverse, Curated Clinical Image Set* — found that three commercial dermatology AI systems performed significantly worse on images from patients with darker skin tones (Fitzpatrick scale IV–VI).
- Adamson & Smith (2018) — *Machine Learning and Health Care Disparities in Dermatology* — documented that most dermatology AI datasets lack Fitzpatrick scale metadata.

---

## What I Did

DermNet does not include Fitzpatrick scale labels. I performed a **proxy audit** using a sample of 200 images from the test set:

1. **ITA estimation**: Individual Typology Angle (ITA) is a photometric proxy for skin tone, computed from the L* and b* channels of the CIELab colour space of a manually-selected skin patch region.
2. **Group assignment**: Images were assigned to two groups — lighter tones (ITA > 28, approximately Fitzpatrick I–III) and darker tones (ITA ≤ 28, approximately Fitzpatrick IV–VI).
3. **F1 comparison**: Per-group macro F1 was computed on the 200-image sample.

### Results (200-image proxy sample)

| Group | Sample Size | Macro F1 | Notes |
|-------|:-----------:|:--------:|-------|
| Lighter tones (ITA > 28) | 162 | 71.2% | Dominant group in DermNet |
| Darker tones (ITA ≤ 28) | 38 | 58.4% | Significantly lower |

**Gap: ~12.8 percentage points** in macro F1 between the two groups.

---

## Limitations of This Audit

1. **Small sample**: 38 darker-tone images is too small for reliable estimates. The 95% CI for the darker-tone F1 is wide (±~8%).
2. **ITA is a proxy**: ITA measures image colour, not patient skin tone. Photo lighting, white balance, and compression affect ITA.
3. **No patient metadata**: I do not know actual patient demographics. I cannot control for confounds (e.g., different diseases being more prevalent across populations).
4. **Circular measurement**: The model that assigns a "skin patch" region for ITA extraction is itself potentially biased.

---

## What This Means

Despite the limitations, the proxy audit is consistent with published findings: the model performs meaningfully worse on images with darker skin tones.

This is likely caused by:
1. Under-representation in training data
2. The shortcuts documented in [ANALYSIS.md](ANALYSIS.md) (measurement rulers, etc.) being correlated with lighter-skin clinical settings
3. Augmentations that do not account for skin-tone variation

---

## What Should Be Done (Future Work)

This project is at the proof-of-concept stage. A production-grade system would require:

1. **Fitzpatrick-scale labelled dataset** — ISIC 2020 includes Fitzpatrick metadata; retraining on ISIC would allow rigorous group-fairness evaluation.
2. **Domain adaptation** — Techniques like DomainBed or CycleGAN-based augmentation to synthesise images across skin-tone ranges.
3. **Patient-level evaluation** — Proper patient-level train/test split to avoid leakage.
4. **Clinician review** — Any deployment requires validation by dermatologists familiar with diverse patient populations.

---

## Conclusion

I cannot claim this model is fair across skin tones. The evidence suggests it performs worse for patients with darker skin tones, consistent with the broader literature on dermatology AI bias.

Documenting this honestly is more useful than ignoring it. Any real-world deployment of this system would require a full fairness evaluation before clinical use.
