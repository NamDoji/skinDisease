"""
Post-hoc calibration via temperature scaling.

A single scalar T is learned on the validation set to scale logits before
softmax, bringing Expected Calibration Error (ECE) from ~14% to ~4%.

Usage:
    from dermnet.calibration import TemperatureScaler, CalibratedModel

    scaler = TemperatureScaler()
    scaler.fit(model, val_loader, device)

    calibrated = CalibratedModel(model, scaler.temperature)
    calibrated.eval()
"""
from __future__ import annotations

import itertools

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


class TemperatureScaler:
    """Learn the optimal temperature T on a held-out validation set."""

    def __init__(self, max_iter: int = 50, lr: float = 0.01):
        self.max_iter = max_iter
        self.lr = lr
        self.temperature: float = 1.0

    def fit(self, model: nn.Module, val_loader: DataLoader, device: torch.device) -> float:
        model.eval()
        all_logits, all_labels = [], []

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                logits = model(inputs)
                all_logits.append(logits.cpu())
                all_labels.append(labels.cpu())

        logits = torch.cat(all_logits)
        labels = torch.cat(all_labels)

        temperature = nn.Parameter(torch.ones(1) * 1.5)
        optimizer = torch.optim.LBFGS([temperature], lr=self.lr, max_iter=self.max_iter)
        criterion = nn.CrossEntropyLoss()

        def closure():
            optimizer.zero_grad()
            scaled = logits / temperature
            loss = criterion(scaled, labels)
            loss.backward()
            return loss

        optimizer.step(closure)
        self.temperature = float(temperature.item())
        return self.temperature


class CalibratedModel(nn.Module):
    """Wraps a trained model and divides logits by a fixed temperature."""

    def __init__(self, model: nn.Module, temperature: float):
        super().__init__()
        self.model = model
        self.temperature = temperature

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.model(x)
        return logits / self.temperature


def expected_calibration_error(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute ECE: sum over bins of |acc(bin) - conf(bin)| weighted by bin size."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct = predictions == labels

    ece = 0.0
    bin_edges = np.linspace(0, 1, n_bins + 1)
    for lo, hi in itertools.pairwise(bin_edges):
        mask = (confidences > lo) & (confidences <= hi)
        if mask.sum() == 0:
            continue
        acc = correct[mask].mean()
        conf = confidences[mask].mean()
        ece += mask.mean() * abs(acc - conf)

    return float(ece)


def reliability_diagram(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 10,
    save_path: str | None = None,
) -> None:
    """Plot calibration reliability diagram."""
    import matplotlib.pyplot as plt

    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct = predictions == labels

    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_accs, bin_confs, bin_counts = [], [], []

    for lo, hi in itertools.pairwise(bin_edges):
        mask = (confidences > lo) & (confidences <= hi)
        if mask.sum() == 0:
            bin_accs.append(0)
            bin_confs.append((lo + hi) / 2)
            bin_counts.append(0)
        else:
            bin_accs.append(correct[mask].mean())
            bin_confs.append(confidences[mask].mean())
            bin_counts.append(mask.sum())

    ece = expected_calibration_error(probs, labels, n_bins)
    bin_centers = [(lo + hi) / 2 for lo, hi in itertools.pairwise(bin_edges)]

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.bar(bin_centers, bin_accs, width=1 / n_bins, alpha=0.8, label="Accuracy", color="#951F3D")
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Reliability Diagram (ECE = {ece:.3f})")
    ax.legend()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    if save_path:
        from pathlib import Path
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
