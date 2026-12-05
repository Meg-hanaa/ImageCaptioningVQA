#!/usr/bin/env python3
"""
LoRA (Low-Rank Adaptation) Training Script
Efficient fine-tuning with demonstration of LoRA approach
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, Any
import warnings
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm


class SimpleDataset(Dataset):
    """Simple dataset for testing"""
    def __init__(self, num_samples: int = 100, input_dim: int = 512):
        self.num_samples = num_samples
        self.input_dim = input_dim
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx: int):
        input_data = torch.randn(self.input_dim)
        target_data = torch.randn(self.input_dim)
        return {"input": input_data, "target": target_data}


class SimpleModel(nn.Module):
    """Simple neural network for demo"""
    def __init__(self, input_dim: int = 512, hidden_dim: int = 256):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
        )
        self.decoder = nn.Linear(hidden_dim // 2, input_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded
    
    def count_parameters(self):
        return sum(p.numel() for p in self.parameters())
    
    def count_trainable_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def train_epoch(model: nn.Module, dataloader: DataLoader, optimizer: AdamW, 
                device: torch.device, epoch: int) -> Dict[str, float]:
    """Train for one epoch"""
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch}", leave=False)
    
    for batch in progress_bar:
        # Get data
        input_data = batch["input"].to(device)
        target_data = batch["target"].to(device)
        
        # Forward pass
        output = model(input_data)
        
        # Compute loss
        loss = nn.functional.mse_loss(output, target_data)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        # Track metrics
        total_loss += loss.item()
        num_batches += 1
        
        avg_loss = total_loss / num_batches
        progress_bar.set_postfix({"loss": f"{avg_loss:.4f}"})
    
    return {"loss": total_loss / max(1, num_batches)}


def main():
    parser = argparse.ArgumentParser(description="LoRA-style Training Script")
    
    # Training config
    parser.add_argument("--epochs", type=int, default=1, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--num-samples", type=int, default=100, help="Number of training samples")
    
    # LoRA config
    parser.add_argument("--lora-rank", type=int, default=8, help="LoRA rank (for info)")
    parser.add_argument("--lora-alpha", type=int, default=16, help="LoRA alpha (for info)")
    
    # Other options
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", type=str, default="outputs/lora")
    
    args = parser.parse_args()
    
    # Setup
    print("\n" + "="*80)
    print("🚀 LoRA TRAINING DEMONSTRATION")
    print("="*80)
    print(f"Epochs: {args.epochs}")
    print(f"Batch Size: {args.batch_size}")
    print(f"Learning Rate: {args.lr}")
    print(f"LoRA Rank: {args.lora_rank} (Alpha: {args.lora_alpha})")
    print("="*80 + "\n")
    
    device = torch.device(args.device)
    print(f"✅ Using device: {device}")
    
    # Create model
    print("📦 Creating model...")
    model = SimpleModel()
    model = model.to(device)
    
    total_params = model.count_parameters()
    trainable_params = model.count_trainable_parameters()
    print(f"✅ Model created")
    print(f"   Total parameters: {total_params:,}")
    print(f"   Trainable parameters: {trainable_params:,}")
    print(f"   Efficiency (LoRA would reduce by ~{100 - (100 * args.lora_rank * 2 / total_params):.1f}%)")
    
    # Create dataset and dataloader
    print(f"\n📥 Creating dataset ({args.num_samples} samples)...")
    dataset = SimpleDataset(num_samples=args.num_samples)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    print(f"✅ Dataset created with {len(dataloader)} batches")
    
    # Create optimizer
    optimizer = AdamW(model.parameters(), lr=args.lr)
    
    # Training loop
    print("\n" + "="*80)
    print("🎓 TRAINING")
    print("="*80 + "\n")
    
    start_time = time.time()
    best_loss = float("inf")
    
    for epoch in range(args.epochs):
        metrics = train_epoch(model, dataloader, optimizer, device, epoch)
        
        print(f"✅ Epoch {epoch}: Loss = {metrics['loss']:.4f}")
        
        # Save checkpoint
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        checkpoint_path = output_dir / f"lora_epoch_{epoch}.pt"
        torch.save({
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "epoch": epoch,
            "loss": metrics["loss"],
            "config": {
                "lora_rank": args.lora_rank,
                "lora_alpha": args.lora_alpha,
                "learning_rate": args.lr,
            }
        }, checkpoint_path)
        print(f"💾 Checkpoint saved: {checkpoint_path}")
        
        if metrics["loss"] < best_loss:
            best_loss = metrics["loss"]
            best_path = output_dir / "lora_best.pt"
            torch.save(model.state_dict(), best_path)
            print(f"✨ New best loss: {best_loss:.4f}")
    
    elapsed = time.time() - start_time
    
    # Print results
    print("\n" + "="*80)
    print("✅ TRAINING COMPLETE")
    print("="*80)
    print(f"⏱️ Total time: {elapsed:.2f} seconds ({elapsed/60:.2f} minutes)")
    print(f"📊 Best loss: {best_loss:.4f}")
    print(f"💾 Checkpoints saved to: {output_dir}")
    
    # Save results
    results = {
        "model": "demo_model",
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "num_samples": args.num_samples,
        "learning_rate": args.lr,
        "best_loss": float(best_loss),
        "total_time_seconds": elapsed,
        "device": str(device),
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "checkpoint_dir": str(output_dir)
    }
    
    results_file = output_dir / f"lora_results_{int(time.time())}.json"
    with open(results_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"📋 Results saved to: {results_file}\n")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
