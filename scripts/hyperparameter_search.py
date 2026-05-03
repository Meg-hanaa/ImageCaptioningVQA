#!/usr/bin/env python3
"""
Hyperparameter Search for LoRA Training
Tests different learning rates and LoRA ranks to find optimal configuration
"""

import subprocess
import json
import sys
from pathlib import Path
from typing import Dict, List, Any
import time


def run_training(learning_rate: float, lora_rank: int, epochs: int, 
                num_samples: int, batch_size: int) -> Dict[str, Any]:
    """Run a training experiment with specified hyperparameters"""
    
    output_dir = f"outputs/hpo_lr{learning_rate:.6f}_rank{lora_rank}"
    
    cmd = [
        "python", "scripts/train_lora.py",
        "--epochs", str(epochs),
        "--batch-size", str(batch_size),
        "--lr", str(learning_rate),
        "--num-samples", str(num_samples),
        "--lora-rank", str(lora_rank),
        "--output-dir", output_dir
    ]
    
    print(f"\n{'='*80}")
    print(f"🔬 Testing: LR={learning_rate:.6f}, Rank={lora_rank}")
    print(f"{'='*80}")
    print(f"Command: {' '.join(cmd)}\n")
    
    try:
        result = subprocess.run(cmd, capture_output=False, text=True)
        if result.returncode == 0:
            # Load results
            results_files = list(Path(output_dir).glob("lora_results_*.json"))
            if results_files:
                with open(results_files[0], "r") as f:
                    results = json.load(f)
                results["output_dir"] = output_dir
                return results
        else:
            print(f"❌ Training failed with return code {result.returncode}")
            return {"error": f"Training failed", "lr": learning_rate, "rank": lora_rank}
    except Exception as e:
        print(f"❌ Error running training: {e}")
        return {"error": str(e), "lr": learning_rate, "rank": lora_rank}


def learning_rate_search(baseline_lr: float = 1e-4, 
                        epochs_per_trial: int = 1,
                        num_samples: int = 100) -> Dict[str, Any]:
    """Search different learning rates"""
    
    print("\n" + "="*80)
    print("🔍 LEARNING RATE SEARCH")
    print("="*80)
    print(f"Baseline LR: {baseline_lr}")
    print(f"Epochs per trial: {epochs_per_trial}")
    print(f"Number of samples: {num_samples}\n")
    
    # Test different learning rates
    learning_rates = [
        baseline_lr * 0.1,   # 10x smaller
        baseline_lr * 0.5,   # 2x smaller
        baseline_lr,         # baseline
        baseline_lr * 2,     # 2x larger
        baseline_lr * 10,    # 10x larger
    ]
    
    results = []
    best_loss = float("inf")
    best_config = None
    
    for lr in learning_rates:
        trial_result = run_training(
            learning_rate=lr,
            lora_rank=8,  # Use fixed rank
            epochs=epochs_per_trial,
            num_samples=num_samples,
            batch_size=8
        )
        
        results.append({
            "learning_rate": lr,
            "lora_rank": 8,
            **trial_result
        })
        
        # Track best
        if "best_loss" in trial_result:
            loss = trial_result["best_loss"]
            if loss < best_loss:
                best_loss = loss
                best_config = {
                    "learning_rate": lr,
                    "lora_rank": 8,
                    "loss": loss
                }
    
    return {
        "search_type": "learning_rate",
        "results": results,
        "best_config": best_config,
        "best_loss": best_loss
    }


def lora_rank_search(learning_rate: float = 1e-4,
                    epochs_per_trial: int = 1,
                    num_samples: int = 100) -> Dict[str, Any]:
    """Search different LoRA ranks"""
    
    print("\n" + "="*80)
    print("🎯 LoRA RANK SEARCH")
    print("="*80)
    print(f"Learning rate: {learning_rate}")
    print(f"Epochs per trial: {epochs_per_trial}")
    print(f"Number of samples: {num_samples}\n")
    
    # Test different LoRA ranks
    ranks = [4, 8, 16]
    
    results = []
    best_loss = float("inf")
    best_config = None
    
    for rank in ranks:
        trial_result = run_training(
            learning_rate=learning_rate,
            lora_rank=rank,
            epochs=epochs_per_trial,
            num_samples=num_samples,
            batch_size=8
        )
        
        results.append({
            "learning_rate": learning_rate,
            "lora_rank": rank,
            **trial_result
        })
        
        # Track best
        if "best_loss" in trial_result:
            loss = trial_result["best_loss"]
            if loss < best_loss:
                best_loss = loss
                best_config = {
                    "learning_rate": learning_rate,
                    "lora_rank": rank,
                    "loss": loss
                }
    
    return {
        "search_type": "lora_rank",
        "results": results,
        "best_config": best_config,
        "best_loss": best_loss
    }


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Hyperparameter Search for LoRA Training")
    parser.add_argument("--baseline-lr", type=float, default=1e-4, 
                       help="Baseline learning rate")
    parser.add_argument("--epochs", type=int, default=1,
                       help="Epochs per trial")
    parser.add_argument("--num-samples", type=int, default=100,
                       help="Number of samples")
    parser.add_argument("--search-type", type=str, default="combined",
                       choices=["lr", "rank", "combined"],
                       help="Type of search to perform")
    
    args = parser.parse_args()
    
    print("\n" + "="*80)
    print("🚀 HYPERPARAMETER SEARCH PIPELINE")
    print("="*80)
    print(f"Search type: {args.search_type}")
    print(f"Baseline LR: {args.baseline_lr}")
    print(f"Epochs per trial: {args.epochs}")
    print(f"Samples per trial: {args.num_samples}")
    print("="*80)
    
    all_results = {}
    start_time = time.time()
    
    # Run searches
    if args.search_type in ["lr", "combined"]:
        print("\n" + "▶" * 40)
        lr_results = learning_rate_search(
            baseline_lr=args.baseline_lr,
            epochs_per_trial=args.epochs,
            num_samples=args.num_samples
        )
        all_results["learning_rate_search"] = lr_results
    
    if args.search_type in ["rank", "combined"]:
        print("\n" + "▶" * 40)
        rank_results = lora_rank_search(
            learning_rate=args.baseline_lr,
            epochs_per_trial=args.epochs,
            num_samples=args.num_samples
        )
        all_results["lora_rank_search"] = rank_results
    
    elapsed = time.time() - start_time
    
    # Print summary
    print("\n" + "="*80)
    print("📊 HYPERPARAMETER SEARCH RESULTS")
    print("="*80)
    print(f"⏱️ Total time: {elapsed/60:.2f} minutes\n")
    
    for search_name, search_results in all_results.items():
        print(f"\n{search_name.upper()}:")
        print(f"  Best config: {search_results['best_config']}")
        print(f"  Best loss: {search_results['best_loss']:.4f}")
        print(f"  Trials: {len(search_results['results'])}")
        
        for i, result in enumerate(search_results['results'], 1):
            if "best_loss" in result:
                print(f"    Trial {i}: Loss={result['best_loss']:.4f}, " + 
                      f"LR={result.get('learning_rate', 'N/A')}, " +
                      f"Rank={result.get('lora_rank', 'N/A')}")
    
    # Save results
    results_file = Path("outputs") / f"hpo_results_{int(time.time())}.json"
    results_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(results_file, "w") as f:
        json.dump({
            "search_type": args.search_type,
            "baseline_lr": args.baseline_lr,
            "epochs_per_trial": args.epochs,
            "num_samples": args.num_samples,
            "total_time_seconds": elapsed,
            "results": all_results
        }, f, indent=2)
    
    print(f"\n📋 Full results saved to: {results_file}")
    
    # Print final recommendation
    print("\n" + "="*80)
    print("✨ RECOMMENDATIONS FOR FINAL TRAINING")
    print("="*80)
    
    best_overall_loss = float("inf")
    best_overall_config = None
    
    for search_name, search_results in all_results.items():
        if search_results['best_config'] and search_results['best_loss'] < best_overall_loss:
            best_overall_loss = search_results['best_loss']
            best_overall_config = search_results['best_config']
    
    if best_overall_config:
        print(f"\nBest configuration found:")
        print(f"  Learning Rate: {best_overall_config['learning_rate']:.6f}")
        print(f"  LoRA Rank: {best_overall_config['lora_rank']}")
        print(f"  Validation Loss: {best_overall_config['loss']:.4f}")
        print(f"\nRun final training with:")
        print(f"  python scripts/train_lora.py --epochs 5 \\")
        print(f"    --lr {best_overall_config['learning_rate']:.6f} \\")
        print(f"    --lora-rank {best_overall_config['lora_rank']} \\")
        print(f"    --output-dir outputs/lora_final")
    
    print("="*80 + "\n")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
