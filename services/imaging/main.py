"""
Imaging Service (port 8001)
===========================

Chest X-ray classification using a DenseNet-121 backbone, with Grad-CAM
visualisations for explainability -- concepts drawn from the DeepLearning.AI
*AI for Medicine* specialization (C1: medical diagnosis).

PyTorch is imported lazily so the service can be packaged and imported in
environments without a GPU or the heavy torch wheel. The model is loaded once
on first use.
"""

from __future__ import annotations

import base64
import io
from functools import lru_cache
from typing import List, Optional

from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel

# The 14 ChestX-ray14 pathologies used throughout the specialization.
PATHOLOGIES: List[str] = [
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pneumonia",
    "Pneumothorax",
    "Consolidation",
    "Edema",
    "Emphysema",
    "Fibrosis",
    "Pleural_Thickening",
    "Hernia",
]


@lru_cache(maxsize=1)
def get_model():
    """Lazily build a DenseNet-121 with a 14-class classification head."""
    import torch  # noqa: F401
    import torch.nn as nn
    from torchvision.models import densenet121

    model = densenet121(weights=None)
    in_features = model.classifier.in_features
    model.classifier = nn.Linear(in_features, len(PATHOLOGIES))
    model.eval()
    return model


def preprocess_image(image_bytes: bytes):
    """Resize/normalise an image to a 1x3x224x224 tensor (ImageNet stats)."""
    import torch
    from PIL import Image
    from torchvision import transforms

    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    tfm = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            ),
        ]
    )
    return tfm(img).unsqueeze(0)


def predict_probabilities(image_bytes: bytes) -> dict:
    """Run the model and return per-pathology probabilities."""
    import torch

    model = get_model()
    x = preprocess_image(image_bytes)
    with torch.no_grad():
        logits = model(x)
        probs = torch.sigmoid(logits).squeeze(0).tolist()
    return {name: float(p) for name, p in zip(PATHOLOGIES, probs)}


def compute_gradcam(image_bytes: bytes, target_class: int) -> str:
    """Compute a Grad-CAM heatmap and return it as a base64-encoded PNG.

    Grad-CAM weights the final convolutional feature maps by the gradient of
    the target class score, producing a coarse localisation map highlighting
    the regions most responsible for the prediction.
    """
    import numpy as np
    import torch
    from PIL import Image

    model = get_model()
    x = preprocess_image(image_bytes)

    activations = {}
    gradients = {}
    target_layer = model.features.denseblock4

    def fwd_hook(_m, _i, output):
        activations["value"] = output.detach()

    def bwd_hook(_m, _gi, grad_output):
        gradients["value"] = grad_output[0].detach()

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)
    try:
        logits = model(x)
        model.zero_grad()
        logits[0, target_class].backward()

        acts = activations["value"][0]          # (C, H, W)
        grads = gradients["value"][0]           # (C, H, W)
        weights = grads.mean(dim=(1, 2))        # (C,)
        cam = torch.relu((weights[:, None, None] * acts).sum(0))
        cam = cam.cpu().numpy()
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
    finally:
        h1.remove()
        h2.remove()

    heat = (cam * 255).astype("uint8")
    img = Image.fromarray(heat).resize((224, 224))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------

app = FastAPI(title="Imaging Service", version="1.0.0")


class PredictResponse(BaseModel):
    probabilities: dict
    top_prediction: str


class GradcamResponse(BaseModel):
    target_class: str
    heatmap_png_base64: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "imaging", "pathologies": PATHOLOGIES}


@app.post("/predict", response_model=PredictResponse)
async def predict_endpoint(file: UploadFile = File(...)) -> PredictResponse:
    image_bytes = await file.read()
    probs = predict_probabilities(image_bytes)
    top = max(probs, key=probs.get)
    return PredictResponse(probabilities=probs, top_prediction=top)


@app.post("/gradcam", response_model=GradcamResponse)
async def gradcam_endpoint(
    file: UploadFile = File(...), target_class: Optional[str] = None
) -> GradcamResponse:
    image_bytes = await file.read()
    if target_class is None or target_class not in PATHOLOGIES:
        probs = predict_probabilities(image_bytes)
        target_class = max(probs, key=probs.get)
    idx = PATHOLOGIES.index(target_class)
    heatmap = compute_gradcam(image_bytes, idx)
    return GradcamResponse(target_class=target_class, heatmap_png_base64=heatmap)


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8001)
