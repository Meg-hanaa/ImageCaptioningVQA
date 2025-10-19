import os
import shutil
from pathlib import Path
import requests
from tqdm import tqdm

def get_free_space_gb(directory):
    """Get free disk space in GB."""
    total, used, free = shutil.disk_usage(directory)
    return free / (1024**3)

def download_file_with_progress(url: str, destination: Path):
    """Downloads a file from a URL to a destination, showing a progress bar."""
    try:
        response = requests.get(url, stream=True, allow_redirects=True, timeout=30)
        response.raise_for_status()  # Raise an exception for bad status codes

        total_size = int(response.headers.get('content-length', 0))
        block_size = 1024  # 1 Kilobyte

        print(f"🔄 Downloading from: {url}")
        print(f"   Saving to: {destination}")
        
        with open(destination, 'wb') as f, tqdm(
            total=total_size, unit='iB', unit_scale=True, desc=destination.name
        ) as pbar:
            for chunk in response.iter_content(chunk_size=block_size):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))
        
        print(f"✅ Download complete!")
        return True

    except requests.exceptions.RequestException as e:
        print(f"❌ An error occurred during download: {e}")
        if destination.exists():
            os.remove(destination) # Clean up partial file
        return False

def download_llava_model():
    """Downloads the LLaVA GGUF model safely using requests."""
    model_url = "https://huggingface.co/Mozilla-Ocho/llava-v1.5-7b-GGUF/resolve/main/llava-v1.5-7b-q4.gguf"
    model_filename = "llava-v1.5-7b-q4.gguf"
    model_size_gb = 4.1  # Approximate size in GB

    # Define paths
    script_dir = Path(__file__).parent.resolve()
    models_dir = script_dir.parent / "models" / "llava"
    model_path = models_dir / model_filename

    models_dir.mkdir(parents=True, exist_ok=True)

    if model_path.exists():
        print(f"✅ Model '{model_filename}' already exists at: {model_path}")
        return

    free_space = get_free_space_gb(models_dir)
    print(f"ℹ️ Available disk space: {free_space:.2f} GB")

    if free_space < model_size_gb:
        print(f"❌ Not enough disk space. Need {model_size_gb} GB, have {free_space:.2f} GB.")
        return

    print(f"✅ Sufficient disk space available. Proceeding with download.")
    if not download_file_with_progress(model_url, model_path):
        print("   Download failed. Please check the error message above.")

if __name__ == "__main__":
    download_llava_model()
