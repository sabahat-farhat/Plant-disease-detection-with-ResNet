"""
PlantVillage dataset loader.

Concept — Image Transforms:
  Every image must be the same size and value range before hitting ResNet.
  - Resize: ResNet-18 expects 224×224 pixels (that's what it was pre-trained on).
  - Normalize: pixel values are scaled to [-1, 1] using ImageNet's mean/std so
    the pre-trained weights "see" the same distribution they were trained on.
  - Augmentation (train only): random flips & rotations create synthetic variety,
    making the model robust to how a farmer holds their phone.

Dataset loading strategy:
  mohanty/PlantVillage has no loadable image config via load_dataset().
  Its 'default' Parquet is a text manifest of file paths like:
      raw/color/Apple___Black_rot/uuid___filename.JPG
  We load that manifest, parse class names from the paths, sample up to
  SAMPLES_PER_CLASS images per class, then download them via huggingface_hub
  (which caches to ~/.cache/huggingface/hub — subsequent runs are instant).
"""

from __future__ import annotations

import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import hf_hub_download
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from training.config import (
    DATASET_CONFIG,
    DATASET_NAME,
    IMAGE_SIZE,
    RANDOM_SEED,
    SAMPLES_PER_CLASS,
    TRAIN_SPLIT,
)

_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD  = [0.229, 0.224, 0.225]

_HF_LOCAL_DIR = Path.home() / ".cache" / "plantvillage_images"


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
        self.samples   = samples
        self.label2idx = label2idx
        self.transform = get_transforms(train)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        local_path, label_str = self.samples[idx]
        img = Image.open(local_path).convert("RGB")
        return self.transform(img), self.label2idx[label_str]


def _download_one(repo_file: str) -> Path:
    """Download a single repo file; return local cached path."""
    local = hf_hub_download(
        repo_id=DATASET_NAME,
        filename=repo_file,
        repo_type="dataset",
        local_dir=str(_HF_LOCAL_DIR),
    )
    return Path(local)


def load_plantvillage(verbose: bool = True):
    """
    Returns train_ds, val_ds, idx2label, label2idx.
    First run downloads ~7 600 images; subsequent runs load from cache instantly.
    """
    print("Loading PlantVillage manifest from HuggingFace…")

    # Step 1 — load the text manifest (always fast, ~4 MB Parquet)
    manifest = load_dataset(
        "parquet",
        data_files={
            "train": f"hf://datasets/{DATASET_NAME}@refs/convert/parquet/default/train/0000.parquet"
        },
        split="train",
    )

    # Step 2 — filter to the chosen variant (color / grayscale / segmented)
    # Path format: raw/{variant}/{ClassName}/uuid___filename.JPG
    prefix = f"raw/{DATASET_CONFIG}/"
    all_paths: list[str] = [row["text"] for row in manifest if row["text"].startswith(prefix)]

    # Step 3 — parse class name from path and group
    by_class: dict[str, list[str]] = defaultdict(list)
    for p in all_paths:
        # e.g. raw/color/Apple___Black_rot/uuid.JPG  →  Apple___Black_rot
        class_name = p.split("/")[2]
        by_class[class_name].append(p)

    if verbose:
        print(f"  Classes found : {len(by_class)}")
        print(f"  Total images  : {len(all_paths):,}")

    # Step 4 — sample and split
    rng = random.Random(RANDOM_SEED)
    train_paths: list[tuple[str, str]] = []   # (repo_path, class_name)
    val_paths:   list[tuple[str, str]] = []

    idx2label: list[str] = sorted(by_class.keys())
    label2idx: dict[str, int] = {n: i for i, n in enumerate(idx2label)}

    for class_name in idx2label:
        items = by_class[class_name][:]
        rng.shuffle(items)
        subset = items[:SAMPLES_PER_CLASS] if SAMPLES_PER_CLASS else items
        split  = int(len(subset) * TRAIN_SPLIT)
        train_paths.extend((p, class_name) for p in subset[:split])
        val_paths.extend((p, class_name) for p in subset[split:])

    rng.shuffle(train_paths)
    rng.shuffle(val_paths)

    # Step 5 — download only the sampled images (cached after first run)
    all_needed = list({p for p, _ in train_paths + val_paths})
    already_cached = [p for p in all_needed if (_HF_LOCAL_DIR / p).exists()]
    to_download    = [p for p in all_needed if not (_HF_LOCAL_DIR / p).exists()]

    if to_download:
        print(f"  Downloading {len(to_download):,} images "
              f"({len(already_cached):,} already cached)…")
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = {pool.submit(_download_one, p): p for p in to_download}
            done = 0
            for fut in as_completed(futures):
                fut.result()          # raises if download failed
                done += 1
                if done % 500 == 0 or done == len(to_download):
                    print(f"    {done}/{len(to_download)} downloaded…")
    else:
        print(f"  All {len(all_needed):,} images already cached.")

    # Step 6 — resolve repo paths → local paths
    def resolve(pairs: list[tuple[str, str]]) -> list[tuple[Path, str]]:
        return [(_HF_LOCAL_DIR / repo_path, cls) for repo_path, cls in pairs]

    if verbose:
        print(f"  Train : {len(train_paths):,} | Val : {len(val_paths):,}")

    train_ds = PlantVillageDataset(resolve(train_paths), label2idx, train=True)
    val_ds   = PlantVillageDataset(resolve(val_paths),   label2idx, train=False)

    return train_ds, val_ds, idx2label, label2idx
