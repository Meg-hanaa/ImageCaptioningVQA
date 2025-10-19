#!/usr/bin/env python3
"""
Model Download Script for VISION Project
Downloads essential AI models: BLIP-2, CLIP, and LLaVA
"""

import os
import sys
from pathlib import Path
import torch
from transformers import (
    Blip2ForConditionalGeneration,
    AutoProcessor,
    CLIPModel,
    CLIPProcessor,
    LlavaForConditionalGeneration,
    LlavaProcessor
)
from huggingface_hub import snapshot_download
import warnings
warnings.filterwarnings("ignore")

# Model configurations
MODELS = {
    "blip2": {
        "model_id": "Salesforce/blip2-opt-2.7b",
        "class": Blip2ForConditionalGeneration,
        "processor_class": AutoProcessor,
        "filename": "blip2_model"
    },
    "clip": {
        "model_id": "openai/clip-vit-base-patch32",
        "class": CLIPModel,
        "processor_class": CLIPProcessor,
        "filename": "clip_model"
    },
    "llava": {
        "model_id": "llava-hf/llava-1.5-7b-hf",
        "class": LlavaForConditionalGeneration,
        "processor_class": LlavaProcessor,
        "filename": "llava_model"
    }
}

def download_model(model_name: str, save_dir: str = "models"):
    """Download a specific model and save it locally"""
    if model_name not in MODELS:
        print(f"❌ Unknown model: {model_name}")
        return False

    config = MODELS[model_name]
    model_path = Path(save_dir) / config["filename"]

    print(f"📥 Downloading {model_name} model ({config['model_id']})...")

    try:
        # Create save directory
        model_path.mkdir(parents=True, exist_ok=True)

        # Download model and processor
        print("   - Downloading model weights...")
        model = config["class"].from_pretrained(
            config["model_id"],
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
            cache_dir=str(model_path)
        )

        print("   - Downloading processor...")
        processor = config["processor_class"].from_pretrained(
            config["model_id"],
            cache_dir=str(model_path)
        )

        # Save model and processor
        print(f"   - Saving to {model_path}...")
        model.save_pretrained(model_path)
        processor.save_pretrained(model_path)

        print(f"✅ {model_name} model downloaded successfully!")
        return True

    except Exception as e:
        print(f"❌ Error downloading {model_name}: {e}")
        return False

def download_all_models(save_dir: str = "models"):
    """Download all essential models"""
    print("🚀 Starting model downloads for VISION project...")
    print(f"   Saving to: {save_dir}")
    print("-" * 60)

    success_count = 0
    total_models = len(MODELS)

    for i, model_name in enumerate(MODELS.keys(), 1):
        print(f"\n[{i}/{total_models}] {model_name.upper()} Model")
        print("-" * 40)

        if download_model(model_name, save_dir):
            success_count += 1

    print("\n" + "=" * 60)
    print(f"📊 Download Summary: {success_count}/{total_models} models downloaded successfully")

    if success_count == total_models:
        print("🎉 All models downloaded successfully!")
        print(f"   Models are saved in: {Path(save_dir).absolute()}")
    else:
        print(f"⚠️  {total_models - success_count} models failed to download")
        print("   Please check your internet connection and disk space")

    return success_count == total_models

def verify_models(save_dir: str = "models"):
    """Verify that models were downloaded correctly"""
    print("\n🔍 Verifying downloaded models...")

    all_exist = True
    for model_name, config in MODELS.items():
        model_path = Path(save_dir) / config["filename"]
        model_file = model_path / "pytorch_model.bin"
        processor_file = model_path / "preprocessor_config.json"

        if model_file.exists() and processor_file.exists():
            size_mb = sum(f.stat().st_size for f in model_path.rglob('*') if f.is_file) / (1024 * 1024)
            print(f"✅ {model_name}: {size_mb:.1f}MB")
        else:
            print(f"❌ {model_name}: Missing files")
            all_exist = False

    return all_exist

if __name__ == "__main__":
    # Create models directory
    models_dir = "models"
    Path(models_dir).mkdir(exist_ok=True)

    # Download all models
    success = download_all_models(models_dir)

    # Verify downloads
    if success:
        verify_models(models_dir)

    sys.exit(0 if success else 1)
