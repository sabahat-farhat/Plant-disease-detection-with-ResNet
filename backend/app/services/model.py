"""
Model singleton — loaded once at startup, reused for every request.

Concept — Softmax + Top-K:
  ResNet outputs raw "logit" scores for each of the 38 classes (can be
  negative, unbounded). torch.softmax converts them into probabilities that
  sum to 1.0. We then pick the top-K highest probabilities to show the user.
  This is the standard pattern for multi-class classification inference.
"""

from __future__ import annotations

import json

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

from app.core.config import settings


_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD  = [0.229, 0.224, 0.225]

_transform = transforms.Compose([
    transforms.Resize((settings.image_size, settings.image_size)),
    transforms.ToTensor(),
    transforms.Normalize(_IMAGENET_MEAN, _IMAGENET_STD),
])


class PlantDiseaseModel:
    def __init__(self):
        with open(settings.classes_path) as f:
            self.idx2label: list[str] = json.load(f)

        # Rebuild the exact same architecture used during training
        self._model = models.resnet18(weights=None)
        in_features = self._model.fc.in_features
        import torch.nn as nn
        self._model.fc = nn.Linear(in_features, settings.num_classes)

        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        state = torch.load(settings.model_path, map_location=self._device)
        self._model.load_state_dict(state)
        self._model.to(self._device)
        self._model.eval()
        print(f"Model loaded from {settings.model_path} on {self._device}")

    @torch.no_grad()
    def predict(self, image: Image.Image, top_k: int = 5) -> dict:
        tensor = _transform(image.convert("RGB")).unsqueeze(0).to(self._device)
        logits = self._model(tensor)                        # shape: [1, 38]
        probs  = F.softmax(logits, dim=1)[0]               # shape: [38]

        top_probs, top_indices = probs.topk(top_k)

        top5 = [
            {"label": self.idx2label[idx.item()], "score": round(prob.item() * 100, 2)}
            for prob, idx in zip(top_probs, top_indices)
        ]
        return {
            "label":      top5[0]["label"],
            "confidence": top5[0]["score"],
            "top5":       top5,
        }


# Module-level singleton — instantiated once when the backend starts
_model_instance: PlantDiseaseModel | None = None


def get_model() -> PlantDiseaseModel:
    global _model_instance
    if _model_instance is None:
        _model_instance = PlantDiseaseModel()
    return _model_instance
