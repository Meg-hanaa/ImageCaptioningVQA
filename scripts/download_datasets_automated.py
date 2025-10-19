#!/usr/bin/env python3
"""
Dataset Download Script for VISION Project
Downloads essential datasets: MS COCO, VQA v2, Flickr, etc.
"""

import os
import sys
from pathlib import Path
import requests
import json
import tarfile
import zipfile
from tqdm import tqdm
import urllib.request
import warnings
warnings.filterwarnings("ignore")

# Dataset configurations
DATASETS = {
    "coco": {
        "name": "MS COCO 2014",
        "url": "http://images.cocodataset.org/zips/train2014.zip",
        "annotations_url": "http://images.cocodataset.org/annotations/annotations_trainval2014.zip",
        "size_gb": 13,
        "description": "Images and captions for training"
    },
    "vqa_v2": {
        "name": "VQA v2.0",
        "questions_url": "https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa/v2_Questions_Train_mscoco.zip",
        "annotations_url": "https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa/v2_Annotations_Train_mscoco.zip",
        "validation_questions_url": "https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa/v2_Questions_Val_mscoco.zip",
        "validation_annotations_url": "https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa/v2_Annotations_Val_mscoco.zip",
        "size_gb": 2,
        "description": "Visual Question Answering dataset"
    },
    "flickr30k": {
        "name": "Flickr30k",
        "images_url": "https://forms.illinois.edu/sec/1713398",
        "captions_url": "https://cs.stanford.edu/people/karpathy/deepimagesent/flickr30k.zip",
        "size_gb": 1.5,
        "description": "30k Flickr images with captions"
    }
}

def download_file(url: str, filename: str, desc: str = ""):
    """Download a file with progress bar"""
    try:
        print(f"📥 Downloading {desc}...")

        # Create request with user agent to avoid blocking
        req = urllib.request.Request(
            url,
            headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
        )

        with urllib.request.urlopen(req) as response:
            total_size = int(response.headers.get('Content-Length', 0))

            with open(filename, 'wb') as file, tqdm(
                desc=desc,
                total=total_size,
                unit='B',
                unit_scale=True,
                unit_divisor=1024,
            ) as pbar:
                while True:
                    chunk = response.read(8192)
                    if not chunk:
                        break
                    file.write(chunk)
                    pbar.update(len(chunk))

        print(f"✅ Downloaded: {filename}")
        return True

    except Exception as e:
        print(f"❌ Error downloading {url}: {e}")
        return False

def extract_archive(archive_path: str, extract_to: str):
    """Extract archive file"""
    try:
        print(f"📦 Extracting {archive_path}...")

        if archive_path.endswith('.zip'):
            with zipfile.ZipFile(archive_path, 'r') as zip_ref:
                zip_ref.extractall(extract_to)
        elif archive_path.endswith('.tar.gz') or archive_path.endswith('.tgz'):
            with tarfile.open(archive_path, 'r:gz') as tar_ref:
                tar_ref.extractall(extract_to)

        print(f"✅ Extracted to: {extract_to}")
        return True

    except Exception as e:
        print(f"❌ Error extracting {archive_path}: {e}")
        return False

def download_coco_dataset(data_dir: str = "data"):
    """Download MS COCO 2014 dataset"""
    print("\n🏞️  Downloading MS COCO 2014 Dataset")
    print("-" * 50)

    coco_dir = Path(data_dir) / "coco"
    coco_dir.mkdir(parents=True, exist_ok=True)

    success = True

    # Download images
    images_zip = coco_dir / "train2014.zip"
    if not images_zip.exists():
        if not download_file(
            DATASETS["coco"]["url"],
            str(images_zip),
            f"COCO Images (~{DATASETS['coco']['size_gb']}GB)"
        ):
            success = False

    # Download annotations
    annotations_zip = coco_dir / "annotations_trainval2014.zip"
    if not annotations_zip.exists():
        if not download_file(
            DATASETS["coco"]["annotations_url"],
            str(annotations_zip),
            "COCO Annotations"
        ):
            success = False

    # Extract files
    if success:
        if images_zip.exists():
            extract_archive(str(images_zip), str(coco_dir))
        if annotations_zip.exists():
            extract_archive(str(annotations_zip), str(coco_dir))

    return success

def download_vqa_dataset(data_dir: str = "data"):
    """Download VQA v2.0 dataset"""
    print("\n❓ Downloading VQA v2.0 Dataset")
    print("-" * 40)

    vqa_dir = Path(data_dir) / "vqa_v2"
    vqa_dir.mkdir(parents=True, exist_ok=True)

    success = True

    # Download training questions
    train_questions_zip = vqa_dir / "v2_Questions_Train_mscoco.zip"
    if not train_questions_zip.exists():
        if not download_file(
            DATASETS["vqa_v2"]["questions_url"],
            str(train_questions_zip),
            "VQA Training Questions"
        ):
            success = False

    # Download training annotations
    train_annotations_zip = vqa_dir / "v2_Annotations_Train_mscoco.zip"
    if not train_annotations_zip.exists():
        if not download_file(
            DATASETS["vqa_v2"]["annotations_url"],
            str(train_annotations_zip),
            "VQA Training Annotations"
        ):
            success = False

    # Download validation questions
    val_questions_zip = vqa_dir / "v2_Questions_Val_mscoco.zip"
    if not val_questions_zip.exists():
        if not download_file(
            DATASETS["vqa_v2"]["validation_questions_url"],
            str(val_questions_zip),
            "VQA Validation Questions"
        ):
            success = False

    # Download validation annotations
    val_annotations_zip = vqa_dir / "v2_Annotations_Val_mscoco.zip"
    if not val_annotations_zip.exists():
        if not download_file(
            DATASETS["vqa_v2"]["validation_annotations_url"],
            str(val_annotations_zip),
            "VQA Validation Annotations"
        ):
            success = False

    # Extract files
    if success:
        for zip_file in vqa_dir.glob("*.zip"):
            extract_archive(str(zip_file), str(vqa_dir))

    return success

def download_flickr30k_dataset(data_dir: str = "data"):
    """Download Flickr30k dataset"""
    print("\n📷 Downloading Flickr30k Dataset")
    print("-" * 40)

    flickr_dir = Path(data_dir) / "flickr30k"
    flickr_dir.mkdir(parents=True, exist_ok=True)

    success = True

    # Download images (Note: This is a manual download from Illinois form)
    print("⚠️  Flickr30k images require manual download from:")
    print("   https://forms.illinois.edu/sec/1713398")
    print("   Please download and place in data/flickr30k/flickr30k-images/")

    # Download captions
    captions_zip = flickr_dir / "flickr30k_captions.zip"
    if not captions_zip.exists():
        if not download_file(
            DATASETS["flickr30k"]["captions_url"],
            str(captions_zip),
            "Flickr30k Captions"
        ):
            success = False

    # Extract captions
    if success and captions_zip.exists():
        extract_archive(str(captions_zip), str(flickr_dir))

    return success

def download_all_datasets(data_dir: str = "data"):
    """Download all essential datasets"""
    print("🚀 Starting dataset downloads for VISION project...")
    print(f"   Saving to: {data_dir}")
    print("-" * 60)

    # Create data directory
    Path(data_dir).mkdir(exist_ok=True)

    datasets_to_download = [
        ("coco", download_coco_dataset),
        ("vqa_v2", download_vqa_dataset),
        ("flickr30k", download_flickr30k_dataset)
    ]

    success_count = 0
    total_datasets = len(datasets_to_download)

    for i, (dataset_name, download_func) in enumerate(datasets_to_download, 1):
        print(f"\n[{i}/{total_datasets}] {DATASETS[dataset_name]['name']}")
        print("-" * 60)

        if download_func(data_dir):
            success_count += 1
            print(f"✅ {dataset_name} downloaded successfully!")
        else:
            print(f"❌ {dataset_name} download failed!")

    print("\n" + "=" * 60)
    print(f"📊 Download Summary: {success_count}/{total_datasets} datasets downloaded successfully")

    if success_count == total_datasets:
        print("🎉 All datasets downloaded successfully!")
        print(f"   Datasets are saved in: {Path(data_dir).absolute()}")
    else:
        print(f"⚠️  {total_datasets - success_count} datasets failed to download")
        print("   Some datasets may require manual download")

    return success_count == total_datasets

def verify_datasets(data_dir: str = "data"):
    """Verify that datasets were downloaded correctly"""
    print("\n🔍 Verifying downloaded datasets...")

    datasets_status = {}

    # Check COCO
    coco_dir = Path(data_dir) / "coco"
    coco_images = coco_dir / "train2014"
    coco_annotations = coco_dir / "annotations"
    datasets_status["coco"] = (
        coco_images.exists() and
        (coco_images / "COCO_train2014_000000000009.jpg").exists() and
        coco_annotations.exists() and
        (coco_annotations / "captions_train2014.json").exists()
    )

    # Check VQA
    vqa_dir = Path(data_dir) / "vqa_v2"
    vqa_questions = vqa_dir / "v2_OpenEnded_mscoco_train2014_questions.json"
    vqa_annotations = vqa_dir / "v2_OpenEnded_mscoco_train2014_annotations.json"
    datasets_status["vqa_v2"] = (
        vqa_questions.exists() and vqa_annotations.exists()
    )

    # Check Flickr30k
    flickr_dir = Path(data_dir) / "flickr30k"
    flickr_results = flickr_dir / "results.csv"
    datasets_status["flickr30k"] = flickr_results.exists()

    all_exist = True
    for dataset, exists in datasets_status.items():
        if exists:
            print(f"✅ {dataset}")
        else:
            print(f"❌ {dataset}")
            all_exist = False

    return all_exist

if __name__ == "__main__":
    # Download all datasets
    success = download_all_datasets("data")

    # Verify downloads
    if success:
        verify_datasets("data")

    sys.exit(0 if success else 1)
