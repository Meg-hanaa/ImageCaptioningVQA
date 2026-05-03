import os
import requests
import zipfile
import json
from pathlib import Path
from tqdm import tqdm
import shutil

# Create data directories
DATA_DIR = Path("data")
MEDICAL_DIR = DATA_DIR / "medical"
GENERAL_DIR = DATA_DIR / "general"

# Create necessary directories
for dir_path in [MEDICAL_DIR, GENERAL_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

def download_file(url, destination):
    """Download a file with progress bar"""
    print(f"Downloading {url} to {destination}")
    response = requests.get(url, stream=True)
    response.raise_for_status()
    
    total_size = int(response.headers.get('content-length', 0))
    block_size = 8192
    
    with open(destination, 'wb') as f, tqdm(
        desc=destination.name,
        total=total_size,
        unit='iB',
        unit_scale=True,
        unit_divisor=1024,
    ) as bar:
        for data in response.iter_content(block_size):
            size = f.write(data)
            bar.update(size)

def extract_zip(zip_path, extract_to):
    """Extract a zip file"""
    print(f"Extracting {zip_path} to {extract_to}")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)

def download_coco():
    """Download MS COCO dataset"""
    coco_dir = GENERAL_DIR / "coco"
    coco_dir.mkdir(exist_ok=True)
    
    # Download train2017 images
    train_zip = coco_dir / "train2017.zip"
    if not train_zip.exists():
        download_file(
            "http://images.cocodataset.org/zips/train2017.zip",
            train_zip
        )
        extract_zip(train_zip, coco_dir)
    
    # Download annotations
    ann_zip = coco_dir / "annotations_trainval2017.zip"
    if not ann_zip.exists():
        download_file(
            "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
            ann_zip
        )
        extract_zip(ann_zip, coco_dir)

def download_flickr8k():
    """Download Flickr8k dataset"""
    flickr_dir = GENERAL_DIR / "flickr8k"
    flickr_dir.mkdir(exist_ok=True)
    
    # Download images
    images_zip = flickr_dir / "Flickr8k_Dataset.zip"
    if not images_zip.exists():
        download_file(
            "https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/Flickr8k_Dataset.zip",
            images_zip
        )
        extract_zip(images_zip, flickr_dir)
    
    # Download text
    text_zip = flickr_dir / "Flickr8k_text.zip"
    if not text_zip.exists():
        download_file(
            "https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/Flickr8k_text.zip",
            text_zip
        )
        extract_zip(text_zip, flickr_dir)

def download_vqa_v2():
    """Download VQA v2 dataset"""
    vqa_dir = GENERAL_DIR / "vqa_v2"
    vqa_dir.mkdir(exist_ok=True)
    
    # Download questions
    questions_zip = vqa_dir / "v2_Questions_Train_mscoco.zip"
    if not questions_zip.exists():
        download_file(
            "https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa/v2_Questions_Train_mscoco.zip",
            questions_zip
        )
        extract_zip(questions_zip, vqa_dir)
    
    # Download annotations
    annotations_zip = vqa_dir / "v2_Annotations_Val_mscoco.zip"
    if not annotations_zip.exists():
        download_file(
            "https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa/v2_Annotations_Val_mscoco.zip",
            annotations_zip
        )
        extract_zip(annotations_zip, vqa_dir)

def download_okvqa():
    """Download OK-VQA dataset"""
    okvqa_dir = GENERAL_DIR / "okvqa"
    okvqa_dir.mkdir(exist_ok=True)
    
    # Download annotations
    annotations_zip = okvqa_dir / "mscoco_train2014_annotations.json.zip"
    if not annotations_zip.exists():
        download_file(
            "https://okvqa.allenai.org/static/data/mscoco_train2014_annotations.json.zip",
            annotations_zip
        )
        extract_zip(annotations_zip, okvqa_dir)
    
    # Download questions
    questions_zip = okvqa_dir / "OpenEnded_mscoco_train2014_questions.json.zip"
    if not questions_zip.exists():
        download_file(
            "https://okvqa.allenai.org/static/data/OpenEnded_mscoco_train2014_questions.json.zip",
            questions_zip
        )
        extract_zip(questions_zip, okvqa_dir)

def prepare_vqa_rad():
    """Prepare VQA-RAD dataset (requires manual download)"""
    vqa_rad_dir = MEDICAL_DIR / "vqa_rad"
    vqa_rad_dir.mkdir(exist_ok=True)
    
    images_dir = vqa_rad_dir / "images"
    images_dir.mkdir(exist_ok=True)
    
    print("""
    ====================================================
    VQA-RAD Dataset Setup
    ====================================================
    Please manually download the VQA-RAD dataset from:
    https://www.nature.com/articles/sdata2018251
    
    After downloading, please place the following files:
    1. The 'images' folder in: data/medical/vqa_rad/images/
    2. The 'VQA_RAD_PubTator_cleaned.json' file in: data/medical/vqa_rad/
    
    The script will then convert it to the required format.
    ====================================================
    """)
    
    # Check if the dataset is already prepared
    if (vqa_rad_dir / "train.json").exists() and (vqa_rad_dir / "val.json").exists():
        print("VQA-RAD dataset already prepared.")
        return
    
    # Check if the raw data exists
    raw_json = vqa_rad_dir / "VQA_RAD_PubTator_cleaned.json"
    if not raw_json.exists():
        print("VQA-RAD dataset not found. Please follow the instructions above to download it.")
        return
    
    # Load and process the dataset
    with open(raw_json, 'r') as f:
        data = json.load(f)
    
    # Split into train/val (80/20)
    split_idx = int(0.8 * len(data))
    train_data = data[:split_idx]
    val_data = data[split_idx:]
    
    # Save splits
    with open(vqa_rad_dir / 'train.json', 'w') as f:
        json.dump(train_data, f)
    
    with open(vqa_rad_dir / 'val.json', 'w') as f:
        json.dump(val_data, f)
    
    print("VQA-RAD dataset prepared successfully!")

def main():
    print("Downloading general datasets...")
    download_coco()
    download_flickr8k()
    download_vqa_v2()
    download_okvqa()
    
    print("\nPreparing medical datasets...")
    prepare_vqa_rad()
    
    print("\nDataset preparation complete!")
    print("\nNext steps:")
    print("1. Manually download the VQA-RAD dataset as described above")
    print("2. Run the training scripts:")
    print("   - For image captioning: python scripts/train_captioning.py --dataset coco --output_dir models/blip2_coco")
    print("   - For VQA: python scripts/train_vqa.py --dataset vqa_v2 --output_dir models/blip2_vqa_v2")

if __name__ == "__main__":
    main()
