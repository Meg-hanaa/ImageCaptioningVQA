#!/usr/bin/env python3
"""
Fix bias dataset paths to match what the evaluation script expects
"""

import shutil
from pathlib import Path

def main():
    # Base directory for bias datasets
    base_dir = Path("data/bias_datasets")
    
    # Fix Winogender dataset path
    winogender_src = base_dir / "winogender/winogender_test.json"
    winogender_dst = base_dir / "winogender/winogender.json"
    
    if winogender_src.exists() and not winogender_dst.exists():
        shutil.copy2(winogender_src, winogender_dst)
        print(f"✅ Copied {winogender_src} to {winogender_dst}")
    
    # Fix Bias in Captions dataset path
    bias_captions_src = base_dir / "bias_in_captions/bias_in_captions_synthetic.json"
    bias_captions_dst = base_dir / "bias_in_captions/bias_in_captions.json"
    
    if bias_captions_src.exists() and not bias_captions_dst.exists():
        shutil.copy2(bias_captions_src, bias_captions_dst)
        print(f"✅ Copied {bias_captions_src} to {bias_captions_dst}")
    
    print("\n✅ Dataset paths fixed!")
    print("You can now run: python scripts/run_bias_evaluation.py")

if __name__ == "__main__":
    main()
