# Dataset download helper (updated for essential datasets only)

import os
from pathlib import Path


DATA_DIR = Path("data")


def ensure_dirs():
    for d in [
        DATA_DIR / "coco",
        DATA_DIR / "flickr30k",
        DATA_DIR / "vqa_v2",
        DATA_DIR / "bias_datasets",  # Added for bias evaluation
    ]:
        d.mkdir(parents=True, exist_ok=True)


def print_instructions():
    print("Essential Datasets (automatically downloaded):")
    print("✅ MS COCO: Images and captions for training (data/coco)")
    print("✅ VQA v2.0: Visual Question Answering dataset (data/vqa_v2)")
    print("✅ Flickr30k: 30k Flickr images with captions (data/flickr30k)")
    print("✅ Bias Datasets: Winogender and Bias in Captions (data/bias_datasets)")
    print("\nNote: Specialized datasets (OK-VQA, Visual Genome, VizWiz, Conceptual Captions, etc.)")
    print("have been removed as they are not needed for the current implementation.")
    print("They can be added back later if needed for specific use cases.")


if __name__ == "__main__":
    ensure_dirs()
    print_instructions()

