#!/usr/bin/env python3
"""
Train all models (BLIP-2, CLIP, LLaVA) on general datasets
"""

import os
import torch
import argparse
import subprocess
from pathlib import Path
from typing import List, Dict, Any, Optional, Union
import json
import time

# Configuration
CONFIG = {
    "blip2": {
        "script": "train_captioning.py",
        "datasets": ["coco", "flickr8k"],
        "default_args": ["num_epochs", "3", "batch_size", "8"],
        "output_dir": "outputs/blip2",
        "supports_device_param": False
    },
    "clip": {
        "script": "train_clip_iu.py",
        "datasets": ["coco"],
        "default_args": ["epochs", "5", "batch_size", "32"],
        "output_dir": "outputs/clip",
        "supports_device_param": True
    },
    "llava": {
        "script": "train_vqa.py",
        "datasets": ["vqa_v2", "okvqa"],
        "default_args": ["num_epochs", "3", "batch_size", "8"],
        "output_dir": "outputs/llava",
        "supports_device_param": False
    }
}

class ModelTrainer:
    def __init__(self, model_type: str, dataset: str, output_dir: str, gpu: int = 0):
        self.model_type = model_type
        self.dataset = dataset
        self.output_dir = Path(output_dir)
        self.gpu = gpu
        self.config = CONFIG[model_type]
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Set device
        self.device = f"cuda:{gpu}" if torch.cuda.is_available() else "cpu"
        
    def build_command(self, extra_args: Optional[Union[Dict[str, str], List[str]]] = None) -> List[str]:
        """Build the command to run the training script"""
        cmd = [
            "python", f"scripts/{self.config['script']}",
            "--dataset", self.dataset,
            "--output_dir", str(self.output_dir),
        ]
        
        # Add default args (in pairs of [--arg, value])
        default_args = self.config.get("default_args", [])
        for i in range(0, len(default_args), 2):
            if i + 1 < len(default_args):
                cmd.extend([f"--{default_args[i].replace('_', '-')}", str(default_args[i+1])])
        
        # Add device as a parameter if the script supports it
        if self.config.get('supports_device_param', False):
            cmd.extend(["--device", self.device])
        
        # Add extra args if provided
        if extra_args:
            if isinstance(extra_args, dict):
                # Handle dictionary input
                for key, value in extra_args.items():
                    cmd.extend([f"--{key.replace('_', '-')}", str(value)])
            elif isinstance(extra_args, list):
                # Handle list input (already formatted as ["--arg1", "value1", "--arg2", "value2"])
                cmd.extend(extra_args)
        
        return cmd
    
    def train(self, extra_args: Optional[Union[Dict[str, str], List[str]]] = None) -> bool:
        """Run the training process"""
        cmd = self.build_command(extra_args)
        
        print("\n" + "=" * 80)
        print(f"🚀 Training {self.model_type.upper()} on {self.dataset.upper()} dataset")
        print(f"💻 Device: {self.device}")
        print(f"📂 Output directory: {self.output_dir}")
        print("\n" + " ".join(cmd))
        print("=" * 80 + "\n")
        
        try:
            # Run the command
            result = subprocess.run(cmd, check=True, text=True, capture_output=True)
            print(result.stdout)
            
            # Save training log
            log_file = self.output_dir / f"training_{self.dataset}_{int(time.time())}.log"
            with open(log_file, 'w') as f:
                f.write(result.stdout)
                
            print(f"\n✅ Training completed! Log saved to {log_file}")
            return True
            
        except subprocess.CalledProcessError as e:
            print(f"\n❌ Training failed with error:")
            print(e.stderr)
            return False

def train_all_models(
    models: Optional[List[str]] = None,
    datasets: Optional[List[str]] = None,
    gpu: int = 0,
    extra_args: Optional[Dict[str, Dict[str, str]]] = None
) -> Dict[str, Dict[str, bool]]:
    """
    Train multiple models on multiple datasets
    
    Args:
        models: List of models to train (blip2, clip, llava)
        datasets: List of datasets to use (coco, flickr8k, vqa_v2, okvqa)
        gpu: GPU index to use
        extra_args: Extra arguments for each model
        
    Returns:
        Dictionary with training results
    """
    if models is None:
        models = list(CONFIG.keys())
    if datasets is None:
        datasets = list(set(d for model in models for d in CONFIG[model]["datasets"]))
    if extra_args is None:
        extra_args = {}
        
    results = {}
    
    for model_type in models:
        if model_type not in CONFIG:
            print(f"⚠️  Unknown model type: {model_type}")
            continue
            
        model_results = {}
        model_config = CONFIG[model_type]
        
        # Filter datasets for this model
        model_datasets = [d for d in datasets if d in model_config["datasets"]]
        
        if not model_datasets:
            print(f"⚠️  No valid datasets for model: {model_type}")
            continue
            
        for dataset in model_datasets:
            output_dir = str(Path(model_config["output_dir"]) / dataset)
            trainer = ModelTrainer(model_type, dataset, output_dir, gpu)
            
            # Get extra args for this model
            model_extra_args = extra_args.get(model_type, {}) if extra_args else {}
            
            # Get dataset-specific args if they exist
            dataset_key = f"{model_type}:{dataset}"
            dataset_specific_args = extra_args.get(dataset_key, {}) if extra_args else {}
            
            # Merge the dictionaries
            all_extra_args = {**model_extra_args, **dataset_specific_args}
            
            # Convert the dictionary to a list of arguments for the command line
            all_extra_args_list = []
            for key, value in all_extra_args.items():
                all_extra_args_list.extend([f"--{key}", str(value)])
            
            # Run training
            success = trainer.train(all_extra_args_list)
            model_results[dataset] = success
            
        results[model_type] = model_results
        
    return results

def main():
    parser = argparse.ArgumentParser(description="Train multiple vision-language models")
    parser.add_argument("--models", nargs="+", default=["blip2", "clip", "llava"],
                        help="Models to train (blip2, clip, llava)")
    parser.add_argument("--datasets", nargs="+", default=None,
                        help="Datasets to use (coco, flickr8k, vqa_v2, okvqa)")
    parser.add_argument("--gpu", type=int, default=0,
                        help="GPU index to use")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override default number of epochs")
    parser.add_argument("--batch-size", type=int, dest="batch_size", default=None,
                        help="Override default batch size")
    parser.add_argument("--data-dir", type=str, dest="data_dir", default="data/general",
                        help="Directory containing the datasets")
    
    # Parse arguments
    args = parser.parse_args()
    
    # Build extra args as dictionaries
    extra_args = {}
    if args.epochs is not None:
        for model in args.models:
            extra_args[model] = {"num_epochs": str(args.epochs)}
    
    if args.batch_size is not None:
        for model in args.models:
            if model in extra_args:
                extra_args[model]["batch_size"] = str(args.batch_size)
            else:
                extra_args[model] = {"batch_size": str(args.batch_size)}
    
    # Add data directory to all models
    for model in args.models:
        if model in extra_args:
            extra_args[model]["data_dir"] = args.data_dir
        else:
            extra_args[model] = {"data_dir": args.data_dir}
    
    # Run training
    results = train_all_models(
        models=args.models,
        datasets=args.datasets,
        gpu=args.gpu,
        extra_args=extra_args
    )
    
    # Print summary
    print("\n" + "=" * 80)
    print("🏁 Training Summary")
    print("=" * 80)
    
    for model, model_results in results.items():
        print(f"\n{model.upper()}:")
        for dataset, success in model_results.items():
            status = "✅ Success" if success else "❌ Failed"
            print(f"  {dataset}: {status}")
    
    print("\n" + "=" * 80)
    print("🎉 All training jobs completed!")
    print("=" * 80)

if __name__ == "__main__":
    main()
