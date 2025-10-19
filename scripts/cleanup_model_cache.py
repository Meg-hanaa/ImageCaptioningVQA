#!/usr/bin/env python3
"""
Clean up Hugging Face model cache and temporary files
"""
import os
import shutil
import json
from pathlib import Path
from huggingface_hub import HfFolder

def get_size(path):
    """Get total size of all files in a directory"""
    return sum(f.stat().st_size for f in path.glob('**/*') if f.is_file())

def format_size(bytes):
    """Convert bytes to human readable format"""
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if bytes < 1024:
            return f"{bytes:.2f} {unit}"
        bytes /= 1024
    return f"{bytes:.2f} PB"

def cleanup_model_cache(model_name="llava-hf/llava-1.5-7b-hf", keep_models_dir=True):
    """Clean up Hugging Face cache for a specific model"""
    print("🔍 Analyzing disk usage...")
    
    # Get Hugging Face cache directory
    cache_dir = Path(HfFolder.path_token)
    if not cache_dir.exists():
        print("✅ No Hugging Face cache directory found.")
        return
    
    # Get model directory
    models_dir = Path("models")
    
    # Calculate current space usage
    cache_size = get_size(cache_dir)
    print(f"Current Hugging Face cache size: {format_size(cache_size)}")
    
    if models_dir.exists():
        models_size = get_size(models_dir)
        print(f"Current models directory size: {format_size(models_size)}")
    
    # Ask for confirmation
    print("\n⚠️  This will clean up temporary files and cache, but keep the final model.")
    response = input("Continue with cleanup? (y/n): ")
    if response.lower() != 'y':
        print("Cleanup cancelled.")
        return
    
    # Clean up Hugging Face cache
    print("\n🧹 Cleaning up Hugging Face cache...")
    try:
        # Find all model files in cache
        model_cache_dirs = list(cache_dir.glob(f"**/{model_name.replace('/', '--')}*"))
        
        if not model_cache_dirs:
            print("✅ No cache files found for this model.")
        else:
            for cache_dir in model_cache_dirs:
                print(f"Removing cache: {cache_dir}")
                shutil.rmtree(cache_dir, ignore_errors=True)
    except Exception as e:
        print(f"⚠️  Error cleaning cache: {e}")
    
    # Clean up any .incomplete files
    print("\n🧹 Cleaning up incomplete downloads...")
    incomplete_files = list(Path(".").rglob("*.incomplete"))
    for f in incomplete_files:
        print(f"Removing incomplete file: {f}")
        f.unlink(missing_ok=True)
    
    # Final size report
    if models_dir.exists():
        final_size = get_size(models_dir)
        print(f"\n✅ Cleanup complete!")
        print(f"Final models directory size: {format_size(final_size)}")
        if 'models_size' in locals():
            print(f"Space saved: {format_size(models_size - final_size)}")
    
    print("\n💡 Tip: You can now safely use the model from the 'models' directory.")

if __name__ == "__main__":
    print("=" * 60)
    print("🤖 Model Cache Cleanup Tool")
    print("=" * 60)
    
    try:
        cleanup_model_cache()
    except Exception as e:
        print(f"❌ An error occurred: {e}")
    
    input("\nPress Enter to exit...")
