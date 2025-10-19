#!/usr/bin/env python3
"""
Download LLaVA model using transformers library
"""
import os
from transformers import AutoTokenizer
from transformers.models.llava.modeling_llava import LlavaForConditionalGeneration
from pathlib import Path

def main():
    print("=" * 60)
    print("🤖 LLaVA Model Downloader (Using Transformers)")
    print("=" * 60)
    
    # Configuration
    model_name = "llava-hf/llava-1.5-7b-hf"
    save_dir = Path("models/llava_model")
    save_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n📡 Downloading model: {model_name}")
    print("This may take a while. Please be patient...\n")
    
    try:
        # Download and save the tokenizer
        print("📥 Downloading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        tokenizer.save_pretrained(save_dir)
        print("✅ Tokenizer downloaded successfully!")
        
        # Download and save the model
        print("\n📥 Downloading model (this is the large part, please wait)...")
        try:
            model = LlavaForConditionalGeneration.from_pretrained(
                model_name,
                trust_remote_code=True
            )
        except Exception as e:
            # If there's an error, try without trust_remote_code
            print("⚠️  First attempt failed, trying with trust_remote_code=False...")
            model = LlavaForConditionalGeneration.from_pretrained(
                model_name,
                trust_remote_code=False
            )
        model.save_pretrained(save_dir)
        print("✅ Model downloaded successfully!")
        
        print(f"\n✨ All files saved to: {save_dir.absolute()}")
        
    except Exception as e:
        print(f"\n❌ An error occurred: {str(e)}")
        print("\nYou may need to check your internet connection and try again.")
    
    input("\nPress Enter to exit...")

if __name__ == "__main__":
    main()
