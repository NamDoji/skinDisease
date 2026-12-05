"""
Out-of-distribution detection and confidence banding.

Uses max-softmax entropy as a simple OOD proxy.
Predictions with high entropy display a "consult a specialist" warning
instead of forcing a top-1 label.

Thresholds (tuned on DermNet validation set):
  entropy < 0.3  → HIGH confidence
  0.3 ≤ entropy < 0.7 → MEDIUM confidence
  entropy ≥ 0.7  → LOW confidence (uncertain)
"""
from __future__ import annotations

import torch
import torch.nn as nn


ENTROPY_HIGH = 0.3
ENTROPY_LOW = 0.7


def softmax_entropy(probs: torch.Tensor) -> float:
    """Compute normalised Shannon entropy of a probability vector."""
    n = probs.shape[-1]
    entropy = -(probs * (probs + 1e-8).log()).sum(dim=-1)
    # Normalise by log(n) so max entropy = 1.0
    return float(entropy / (torch.tensor(n).float().log() + 1e-8))


def confidence_band(entropy: float) -> str:
    """Map entropy to a confidence label."""
    if entropy < ENTROPY_HIGH:
        return "HIGH"
    elif entropy < ENTROPY_LOW:
        return "MEDIUM"
    return "LOW"


def predict_with_confidence(
    model: nn.Module,
    tensor: torch.Tensor,
    class_names: list[str],
    top_k: int = 5,
) -> dict:
    """
    Run inference and return prediction with confidence band.

    Returns:
        {
            "prediction": str,
            "confidence": float,
            "confidence_band": "HIGH" | "MEDIUM" | "LOW",
            "entropy": float,
            "top_k": [{"class": str, "prob": float}, ...],
            "uncertain": bool,
        }
    """
    model.eval()
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze()

    entropy = softmax_entropy(probs)
    band = confidence_band(entropy)

    top_probs, top_indices = probs.topk(min(top_k, len(class_names)))
    top_list = [
        {"class": class_names[idx.item()], "prob": prob.item()}
        for idx, prob in zip(top_indices, top_probs)
    ]

    return {
        "prediction": class_names[top_indices[0].item()],
        "confidence": top_probs[0].item(),
        "confidence_band": band,
        "entropy": entropy,
        "top_k": top_list,
        "uncertain": band == "LOW",
    }
