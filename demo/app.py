"""
Gradio demo for the skin disease classifier.

Deploy to HuggingFace Spaces:
  1. Create a new Space (Gradio SDK)
  2. Push this demo/ folder + src/ + configs/ + setup.py
  3. Upload best_calibrated.pt to the Space (or load from HF Hub)

Run locally:
  pip install -e ".[demo]"
  python demo/app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import cv2
import gradio as gr
import numpy as np
import torch

from dermnet.calibration import CalibratedModel
from dermnet.config import load_config
from dermnet.gradcam import GradCAM, get_target_layer, overlay_heatmap
from dermnet.model import build_model
from dermnet.ood import predict_with_confidence
from dermnet.transforms import get_inference_transforms

CHECKPOINT_PATH = Path(__file__).parent.parent / "outputs/checkpoints/best_calibrated.pt"
CONFIG_PATH = Path(__file__).parent.parent / "configs/default.yaml"

CLASSES_PATH = Path(__file__).parent.parent / "data/processed/classes.csv"

_model = None
_class_names = None
_cfg = None
_device = None


def _load_model():
    global _model, _class_names, _cfg, _device
    if _model is not None:
        return

    import pandas as pd

    _cfg = load_config(str(CONFIG_PATH))
    _device = torch.device("cpu")

    if not CLASSES_PATH.exists():
        raise FileNotFoundError(
            "classes.csv not found — run: python scripts/prepare_data.py"
        )
    _class_names = pd.read_csv(CLASSES_PATH, index_col=0)["class_name"].tolist()

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found at {CHECKPOINT_PATH}.\n"
            "Run: make train && python scripts/calibrate.py"
        )

    ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    base = build_model(
        backbone=ckpt.get("backbone", _cfg.model.backbone),
        num_classes=ckpt.get("num_classes", _cfg.data.num_classes),
        pretrained=False,
        dropout=0.0,
    )
    base.load_state_dict(ckpt["model_state"])
    temperature = ckpt.get("temperature", 1.0)
    _model = CalibratedModel(base, temperature)
    _model.eval()


def classify(image: np.ndarray):
    """Main inference function called by Gradio."""
    if image is None:
        return "Please upload an image.", None, ""

    _load_model()

    transform = get_inference_transforms(_cfg.data.image_size)
    tensor = transform(image=image)["image"].unsqueeze(0).to(_device)

    result = predict_with_confidence(_model, tensor, _class_names, top_k=5)

    # Build results text
    confidence_band = result["confidence_band"]
    band_emoji = {"HIGH": "🟢", "MEDIUM": "🟡", "LOW": "🔴"}[confidence_band]

    if confidence_band == "LOW":
        summary = (
            "⚠️ **Uncertain prediction** — entropy too high for a reliable answer.\n\n"
            "The model is not confident enough to give a meaningful result for this image.\n"
            "**Please consult a qualified dermatologist.**"
        )
    else:
        top = result["top_k"][0]
        summary = (
            f"{band_emoji} **{top['class']}** — {top['prob']*100:.1f}% confidence\n\n"
        )
        summary += "**Top 5 predictions:**\n"
        for i, item in enumerate(result["top_k"], 1):
            bar = "█" * int(item["prob"] * 20)
            summary += f"{i}. {item['class']:<35} {item['prob']*100:5.1f}%  {bar}\n"

        if confidence_band == "MEDIUM":
            summary += "\n⚠️ Medium confidence — treat result with caution."

    # Grad-CAM overlay
    gradcam_img = None
    try:
        base_model = _model.model if hasattr(_model, "model") else _model
        target_layer = get_target_layer(base_model)
        gc = GradCAM(base_model, target_layer)
        heatmap = gc(tensor)
        gc.remove_hooks()

        img_uint8 = image.astype(np.uint8) if image.dtype != np.uint8 else image
        img_resized = cv2.resize(img_uint8, (_cfg.data.image_size, _cfg.data.image_size))
        gradcam_img = overlay_heatmap(img_resized, heatmap)
    except Exception:  # noqa: BLE001, S110
        pass

    disclaimer = (
        "⚠️ **Medical disclaimer**: This tool is for educational purposes only. "
        "It is not a clinical diagnostic device and has not been validated for medical use. "
        "Always consult a qualified dermatologist."
    )

    return summary, gradcam_img, disclaimer


demo = gr.Interface(
    fn=classify,
    inputs=gr.Image(type="numpy", label="Upload a skin image"),
    outputs=[
        gr.Markdown(label="Prediction"),
        gr.Image(label="Grad-CAM (what the model is looking at)"),
        gr.Markdown(label="Disclaimer"),
    ],
    title="🔬 Skin Disease Classifier",
    description=(
        "Upload a skin image to classify it into one of 23 skin disease categories. "
        "The Grad-CAM overlay shows which regions of the image the model focused on. "
        "Built by Đỗ Bảo Nam · EfficientNet-B0 fine-tuned on DermNet · "
        "[Source code](https://github.com/NamDoji/skinDisease)"
    ),
    examples=[],
    allow_flagging="never",
)

if __name__ == "__main__":
    demo.launch()
