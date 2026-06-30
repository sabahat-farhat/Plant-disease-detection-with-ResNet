"""
Standalone evaluation script — run after training to get detailed metrics.
Prints accuracy, per-class report, and saves a confusion matrix PNG.

Usage:
    python -m training.evaluate
"""

from __future__ import annotations

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import models

from training.config import BATCH_SIZE, NUM_CLASSES, OUTPUT_DIR
from training.dataset import load_plantvillage
from training.train import build_model


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load class names
    classes_path = os.path.join(OUTPUT_DIR, "classes.json")
    if not os.path.exists(classes_path):
        raise FileNotFoundError("Run training/train.py first to generate classes.json")
    with open(classes_path) as f:
        idx2label: list[str] = json.load(f)

    # Load model
    model = build_model(NUM_CLASSES).to(device)
    model.load_state_dict(
        torch.load(os.path.join(OUTPUT_DIR, "best_model.pt"), map_location=device)
    )
    model.eval()

    # Validation set
    _, val_ds, _, _ = load_plantvillage(verbose=False)
    loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    all_preds, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            preds = model(imgs).argmax(1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)

    acc = (all_preds == all_labels).mean()
    print(f"\nVal Accuracy: {acc:.4f} ({acc*100:.2f}%)\n")
    print(classification_report(all_labels, all_preds, target_names=idx2label))

    # Confusion matrix (can be large — 38×38)
    cm = confusion_matrix(all_labels, all_preds)
    fig, ax = plt.subplots(figsize=(16, 14))
    im = ax.imshow(cm, cmap="Blues")
    plt.colorbar(im, ax=ax)
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(idx2label, rotation=90, fontsize=6)
    ax.set_yticklabels(idx2label, fontsize=6)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix — PlantVillage")
    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
    plt.savefig(out_path, dpi=120)
    print(f"Confusion matrix saved to {out_path}")


if __name__ == "__main__":
    main()
