"""
Run this ONCE to find which HuggingFace PlantVillage dataset works on your machine.
    python -m training.probe_dataset
"""
from datasets import load_dataset

CANDIDATES = [
    ("gtsaidata/Plant-Disease-Image-Dataset", None),
    ("BrandonFors/Plant-Diseases-PlantVillage-Dataset", None),
    ("avkhalkar/PlantVillage", None),
    ("aymen31/PlantVillage", None),
    ("mohanty/PlantVillage", "color"),
    ("mohanty/PlantVillage", "grayscale"),
    ("mohanty/PlantVillage", "segmented"),
]

for name, config in CANDIDATES:
    try:
        args = [name] + ([config] if config else [])
        ds = load_dataset(*args, split="train", trust_remote_code=True)
        first = ds[0]
        print(f"\n✓  {name}")
        print(f"   columns : {list(ds.features.keys())}")
        print(f"   size    : {len(ds):,}")
        # Show label info
        for col, feat in ds.features.items():
            print(f"   {col}: {feat}")
        img_val = first.get("image") or first.get("img") or first.get("Image")
        print(f"   first image type: {type(img_val)}")
    except Exception as e:
        print(f"\n✗  {name}  →  {e}")
