"""
Fine-tune ResNet-18 on PlantVillage using transfer learning.

Concept — Transfer Learning:
  ResNet-18 was trained on ImageNet (1.2 M images, 1000 classes).
  Its early layers detect universal features: edges, textures, colour blobs.
  We FREEZE those layers (no gradient updates) and only train the final
  "head" — a single Linear layer that maps 512 features → 38 plant classes.
  This is fast (few trainable params) and avoids overfitting on small data.

  Strategy used here: "feature extraction" — freeze all except fc layer.
  Alternative: "full fine-tuning" — unfreeze everything with a tiny LR.
  Industry default is to start with feature extraction, then unfreeze if needed.
"""

from __future__ import annotations

import json
import os
import time

import mlflow
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models

from training.config import (
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
    MLFLOW_EXPERIMENT,
    MODEL_NAME,
    NUM_CLASSES,
    OUTPUT_DIR,
    RANDOM_SEED,
)
from training.dataset import load_plantvillage

torch.manual_seed(RANDOM_SEED)


def build_model(num_classes: int) -> nn.Module:
    """Load pre-trained ResNet-18 and replace the classification head."""
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)

    # Freeze all layers — we don't want to lose ImageNet features
    for param in model.parameters():
        param.requires_grad = False

    # Replace the final fully-connected layer (512 → 1000) with (512 → num_classes)
    # Only THIS layer will be trained; requires_grad defaults to True for new layers
    in_features = model.fc.in_features          # 512 for ResNet-18
    model.fc = nn.Linear(in_features, num_classes)

    return model


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * imgs.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += imgs.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def val_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        total_loss += loss.item() * imgs.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += imgs.size(0)
    return total_loss / total, correct / total


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Data ────────────────────────────────────────────────────────────────
    train_ds, val_ds, idx2label, label2idx = load_plantvillage()
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # ── Model ────────────────────────────────────────────────────────────────
    num_classes = len(idx2label)      # derived from actual data, not hardcoded
    model = build_model(num_classes).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"Trainable params: {trainable:,} / {total:,}  ({100*trainable/total:.1f}%)")

    criterion = nn.CrossEntropyLoss()
    # Only pass parameters that need gradients to the optimizer
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.5)

    # ── MLflow ──────────────────────────────────────────────────────────────
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    with mlflow.start_run():
        mlflow.log_params({
            "model": MODEL_NAME,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "num_classes": NUM_CLASSES,
            "trainable_params": trainable,
            "device": str(device),
        })

        best_val_acc = 0.0
        for epoch in range(1, EPOCHS + 1):
            t0 = time.time()
            tr_loss, tr_acc = train_epoch(model, train_loader, criterion, optimizer, device)
            vl_loss, vl_acc = val_epoch(model, val_loader, criterion, device)
            scheduler.step()
            elapsed = time.time() - t0

            print(
                f"Epoch {epoch}/{EPOCHS}  "
                f"train_loss={tr_loss:.4f}  train_acc={tr_acc:.3f}  "
                f"val_loss={vl_loss:.4f}  val_acc={vl_acc:.3f}  "
                f"({elapsed:.0f}s)"
            )
            mlflow.log_metrics({
                "train_loss": tr_loss, "train_acc": tr_acc,
                "val_loss":   vl_loss, "val_acc":   vl_acc,
            }, step=epoch)

            if vl_acc > best_val_acc:
                best_val_acc = vl_acc
                torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "best_model.pt"))

        mlflow.log_metric("best_val_acc", best_val_acc)
        print(f"\nBest val accuracy: {best_val_acc:.3f}")

        # ── Save artefacts ───────────────────────────────────────────────────
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        # Save final model weights too
        torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "last_model.pt"))

        # Save class names so the backend can decode predictions
        with open(os.path.join(OUTPUT_DIR, "classes.json"), "w") as f:
            json.dump(idx2label, f, indent=2)

        print(f"Model saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
