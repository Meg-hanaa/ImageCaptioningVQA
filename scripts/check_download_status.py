#!/usr/bin/env python3
"""
Check the download status of LLaVA model files
"""
import os
from pathlib import Path
import json
from tqdm import tqdm

# Model information
MODEL_ID = "llava-hf/llava-1.5-7b-hf"
SAVE_DIR = Path("models/llava_model")

# Expected files and their approximate sizes in bytes (from model card)
EXPECTED_FILES = {
    "pytorch_model-00001-of-00003.bin": 4.9 * 1024**3,  # 4.9GB
    "pytorch_model-00002-of-00003.bin": 4.9 * 1024**3,  # 4.9GB
    "pytorch_model-00003-of-00003.bin": 3.7 * 1024**3,  # 3.7GB
    "pytorch_model.bin.index.json": 10 * 1024**2,       # 10MB
    "config.json": 1 * 1024**2,                         # 1MB
    "preprocessor_config.json": 1 * 1024**2,            # 1MB
    "special_tokens_map.json": 1 * 1024**2,             # 1MB
    "tokenizer_config.json": 1 * 1024**2,               # 1MB
    "tokenizer.json": 10 * 1024**2,                     # 10MB
    "tokenizer.model": 1 * 1024**2,                     # 1MB
    "vocab.json": 1 * 1024**2,                          # 1MB
}

def get_file_size(path):
    """Get file size in bytes"""
    try:
        return os.path.getsize(path)
    except OSError:
        return 0

def check_download_status():
    """Check the download status of LLaVA model files"""
    print("🔍 Checking LLaVA download status...")
    
    # Check if the directory exists
    if not SAVE_DIR.exists():
        print("❌ LLaVA model directory not found. Download hasn't started yet.")
        return
    
    # Check for model files
    total_expected = sum(EXPECTED_FILES.values())
    total_downloaded = 0
    missing_files = []
    partial_files = []
    complete_files = []
    
    for file, expected_size in EXPECTED_FILES.items():
        file_path = SAVE_DIR / file
        if file_path.exists():
            actual_size = get_file_size(file_path)
            if actual_size >= expected_size * 0.95:  # 95% of expected size is good enough
                status = "✅ Complete"
                complete_files.append((file, actual_size))
                total_downloaded += actual_size
            else:
                status = f"🟡 Partial ({(actual_size/expected_size)*100:.1f}%)"
                partial_files.append((file, actual_size, expected_size))
        else:
            status = "❌ Missing"
            missing_files.append(file)
        
        print(f"{status} - {file} (expected: {expected_size/1024**3:.2f}GB)")
    
    # Print summary
    print("\n📊 Download Summary:")
    print(f"Total expected: {total_expected/1024**3:.2f} GB")
    print(f"Total downloaded: {total_downloaded/1024**3:.2f} GB"
          f" ({(total_downloaded/total_expected)*100:.1f}%)")
    print(f"Complete files: {len(complete_files)}/{len(EXPECTED_FILES)}")
    
    if partial_files:
        print("\n🟡 Partially downloaded files:")
        for file, current, expected in partial_files:
            print(f"- {file}: {current/1024**3:.2f}GB / {expected/1024**3:.2f}GB "
                  f"({(current/expected)*100:.1f}%)")
    
    if missing_files:
        print(f"\n❌ Missing files: {len(missing_files)}")
        for file in missing_files[:5]:  # Show first 5 missing files
            print(f"- {file}")
        if len(missing_files) > 5:
            print(f"... and {len(missing_files) - 5} more")
    
    # Check for cache files that might indicate progress
    cache_dir = SAVE_DIR / "models--llava-hf--llava-1.5-7b-hf"
    if cache_dir.exists():
        print("\n🔍 Found Hugging Face cache directory. Checking for in-progress downloads...")
        in_progress = list(cache_dir.rglob("*.incomplete"))
        if in_progress:
            print(f"Found {len(in_progress)} in-progress downloads:")
            for f in in_progress:
                print(f"- {f.relative_to(cache_dir)}")
        else:
            print("No active downloads found in cache.")

if __name__ == "__main__":
    check_download_status()
