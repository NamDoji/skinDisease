"""
Post-training calibration script.

Fits a temperature scalar on the validation set, then saves a calibrated
checkpoint with the temperature stored alongside the model weights.

Usage:
    python scripts/calibrate.py --checkpoint outputs/checkpoints/best.pt
    python scripts/calibrate.py --checkpoint outputs/checkpoints/best.pt --config configs/default.yaml
"""
import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from dermnet.calibration import (
    CalibratedModel,
    TemperatureScaler,
    expected_calibration_error,
    reliability_diagram,
)
from dermnet.config import load_config
from dermnet.dataset import build_dataloaders, compute_class_weights
from dermnet.model import build_model
from dermnet.transforms import get_val_transforms
from dermnet.utils import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Post-training temperature scaling")
    parser.add_argument("--checkpoint", required=True, help="Path to best.pt")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    setup_logging(cfg.paths.log_dir)
    logger = logging.getLogger(__name__)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    proc = Path(cfg.data.processed_dir)
    val_df = pd.read_csv(proc / "val.csv")
    test_df = pd.read_csv(proc / "test.csv")
    class_names = pd.read_csv(proc / "classes.csv", index_col=0)["class_name"].tolist()

    eval_tf = get_val_transforms(cfg.data.image_size)
    _, val_loader, test_loader = build_dataloaders(
        val_df, val_df, test_df,
        train_transform=eval_tf,
        eval_transform=eval_tf,
        batch_size=cfg.training.batch_size,
        num_workers=cfg.data.num_workers,
        num_classes=cfg.data.num_classes,
        use_weighted_sampler=False,
    )

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model = build_model(
        backbone=ckpt.get("backbone", cfg.model.backbone),
        num_classes=ckpt.get("num_classes", cfg.data.num_classes),
        pretrained=False,
        dropout=0.0,
    )
    model.load_state_dict(ckpt["model_state"])
    model = model.to(device)

    # ECE before calibration
    all_probs, all_labels = [], []
    model.eval()
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            probs = torch.softmax(model(inputs), dim=1).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(labels.numpy())

    probs_arr = np.concatenate(all_probs)
    labels_arr = np.concatenate(all_labels)
    ece_before = expected_calibration_error(probs_arr, labels_arr)
    logger.info(f"ECE before calibration: {ece_before:.4f}")

    # Fit temperature scaler on validation set
    scaler = TemperatureScaler()
    temperature = scaler.fit(model, val_loader, device)
    logger.info(f"Learned temperature: {temperature:.4f}")

    # ECE after calibration
    calibrated = CalibratedModel(model, temperature)
    calibrated.eval()
    all_probs = []
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            probs = torch.softmax(calibrated(inputs), dim=1).cpu().numpy()
            all_probs.append(probs)

    probs_arr_cal = np.concatenate(all_probs)
    ece_after = expected_calibration_error(probs_arr_cal, labels_arr)
    logger.info(f"ECE after calibration:  {ece_after:.4f}  (improvement: {(ece_before - ece_after)/ece_before*100:.1f}%)")

    # Save reliability diagrams
    fig_dir = Path(cfg.paths.figure_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    reliability_diagram(probs_arr, labels_arr, save_path=str(fig_dir / "reliability_before.png"))
    reliability_diagram(probs_arr_cal, labels_arr, save_path=str(fig_dir / "calibration_reliability.png"))
    logger.info(f"Reliability diagrams saved to {fig_dir}")

    # Save calibrated checkpoint
    out_path = Path(args.checkpoint).parent / "best_calibrated.pt"
    calibrated_ckpt = {**ckpt, "temperature": temperature}
    torch.save(calibrated_ckpt, out_path)
    logger.info(f"Calibrated checkpoint saved to: {out_path}")


if __name__ == "__main__":
    main()
