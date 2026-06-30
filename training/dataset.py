"""
PlantVillage dataset loader.

Concept — Image Transforms:
  Every image must be the same size and value range before hitting ResNet.
  - Resize: ResNet-18 expects 224×224 pixels (that's what it was pre-trained on).
  - Normalize: pixel values are scaled to [-1, 1] using ImageNet's mean/std so
    the pre-trained weights "see" the same distribution they were trained on.
  - Augmentation (train only): random flips & rotations create synthetic variety,
    making the model robust to how a farmer holds their phone.
"""

from __future__ import annotations

import random
from collections import defaultdict

import numpy as np
from datasets import load_dataset
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from training.config import (
    DATASET_NAME,
    IMAGE_SIZE,
    RANDOM_SEED,
    SAMPLES_PER_CLASS,
    TRAIN_SPLIT,
)

# ImageNet statistics — must match what ResNet was pre-trained with
_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms(train: bool) -> transforms.Compose:
    if train:
        return transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(_IMAGENET_MEAN, _IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(_IMAGENET_MEAN, _IMAGENET_STD),
    ])


class PlantVillageDataset(Dataset):
    def __init__(self, samples: list[dict], label2idx: dict[str, int], train: bool):
        self.samples = samples
        self.label2idx = label2idx
        self.transform = get_transforms(train)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        item = self.samples[idx]
        # HuggingFace returns PIL images directly in the "image" column
        img: Image.Image = item["image"].convert("RGB")
        label_idx = self.label2idx[item["label"]]
        return self.transform(img), label_idx


def load_plantvillage(verbose: bool = True):
    """Download (or use cache) and return train/val datasets + metadata."""
    print("Loading PlantVillage dataset from HuggingFace (cached after first run)…")
    raw = load_dataset(DATASET_NAME, split="train", trust_remote_code=True)

    # Build label → index mapping from the dataset's ClassLabel feature
    label_feature = raw.features["label"]
    idx2label: list[str] = label_feature.names          # list[str], index = class id
    label2idx: dict[str, int] = {n: i for i, n in enumerate(idx2label)}

    # Group by class so we can subsample evenly
    by_class: dict[int, list] = defaultdict(list)
    for item in raw:
        by_class[item["label"]].append(item)

    rng = random.Random(RANDOM_SEED)
    train_samples, val_samples = [], []

    for cls_idx, items in by_class.items():
        rng.shuffle(items)
        subset = items[:SAMPLES_PER_CLASS] if SAMPLES_PER_CLASS else items
        # Convert numeric label back to string for our Dataset class
        labelled = [{"image": s["image"], "label": idx2label[cls_idx]} for s in subset]
        split = int(len(labelled) * TRAIN_SPLIT)
        train_samples.extend(labelled[:split])
        val_samples.extend(labelled[split:])

    rng.shuffle(train_samples)
    rng.shuffle(val_samples)

    if verbose:
        print(f"  Classes : {len(idx2label)}")
        print(f"  Train   : {len(train_samples):,} images")
        print(f"  Val     : {len(val_samples):,} images")

    train_ds = PlantVillageDataset(train_samples, label2idx, train=True)
    val_ds   = PlantVillageDataset(val_samples,   label2idx, train=False)

    return train_ds, val_ds, idx2label, label2idx
