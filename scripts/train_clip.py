#!/usr/bin/env python3
"""
Train CLIP model on COCO dataset for image-text matching
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
import numpy as np
from tqdm import tqdm
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import json
from PIL import Image
from datasets import load_dataset
import open_clip
from torchvision import transforms
from torch.utils.tensorboard import SummaryWriter

class CLIPDataset(torch.utils.data.Dataset):
    def __init__(self, dataset_name: str = 'coco', split: str = 'train', data_dir: str = 'data'):
        """
        Initialize CLIP dataset
        Args:
            dataset_name: Name of the dataset ('coco', 'flickr8k', 'iu')
            split: Dataset split ('train', 'val', 'test')
            data_dir: Directory containing the dataset (for IU)
        """
        self.dataset_name = dataset_name
        self.split = split
        self.data_dir = data_dir
        self.preprocess = self._get_preprocess()

        self.samples = []
        if dataset_name == 'coco':
            self.dataset = load_dataset('HuggingFaceM4/COCO', split=split)
            for i, item in enumerate(self.dataset):
                if 'image' in item and 'sentences' in item and len(item['sentences']) > 0:
                    self.samples.append(i)
        elif dataset_name == 'flickr8k':
            self.dataset = load_dataset('ydshieh/coco_dataset_script', '2014', split=split)
            for i, item in enumerate(self.dataset):
                if 'image' in item and 'sentences' in item and len(item['sentences']) > 0:
                    self.samples.append(i)
        elif dataset_name == 'iu':
            import pandas as pd
            import os
            iu_dir = os.path.join(data_dir, 'medical', 'iu')
            reports_csv = os.path.join(iu_dir, 'indiana_reports.csv')
            projections_csv = os.path.join(iu_dir, 'indiana_projections.csv')
            reports_df = pd.read_csv(reports_csv)
            proj_df = pd.read_csv(projections_csv)
            merged = proj_df.merge(reports_df, on='uid', how='inner')
            def build_report(row):
                imp = str(row.get('impression', '')).strip()
                find = str(row.get('findings', '')).strip()
                if imp and imp.lower() != 'nan':
                    return imp
                return find
            images_root = os.path.join(iu_dir, 'images', 'images_normalized')
            samples = []
            for _, row in merged.iterrows():
                img_path = os.path.join(images_root, str(row['filename']))
                report_text = build_report(row)
                if os.path.isfile(img_path) and report_text:
                    samples.append({'image_path': img_path, 'caption': report_text})
            # Deterministic 80/20 split by filename
            samples.sort(key=lambda x: x['image_path'])
            split_idx = int(0.8 * len(samples))
            if split == 'train':
                self.samples = samples[:split_idx]
            else:
                self.samples = samples[split_idx:]
        else:
            raise ValueError(f"Unsupported dataset: {dataset_name}")
    
    def _get_preprocess(self):
        """Get image preprocessing transform"""
        return transforms.Compose([
            transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.48145466, 0.4578275, 0.40821073],
                std=[0.26862954, 0.26130258, 0.27577711]
            )
        ])
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if self.dataset_name == 'iu':
            item = self.samples[idx]
            image = Image.open(item['image_path']).convert('RGB')
            image = self.preprocess(image)
            caption = item['caption']
            return {
                'image': image,
                'caption': caption,
                'image_id': idx
            }
        else:
            item = self.dataset[self.samples[idx]]
            image = item['image'].convert('RGB')
            image = self.preprocess(image)
            captions = item['sentences']
            caption = captions[np.random.randint(len(captions))]
            return {
                'image': image,
                'caption': caption,
                'image_id': item.get('image_id', idx)
            }

def collate_fn(batch):
    """Collate function for DataLoader"""
    images = torch.stack([item['image'] for item in batch])
    captions = [item['caption'] for item in batch]
    image_ids = [item['image_id'] for item in batch]
    
    return {
        'images': images,
        'captions': captions,
        'image_ids': image_ids
    }

class CLIPTrainer:
    def __init__(
        self,
        model_name: str = 'ViT-B-32',
        pretrained: str = 'openai',
        dataset_name: str = 'coco',
        batch_size: int = 32,
        num_epochs: int = 5,
        learning_rate: float = 5e-5,
        warmup_steps: int = 1000,
        output_dir: str = 'outputs/clip',
        log_dir: str = 'runs/clip',
        device: str = 'cuda:0',
        precision: str = 'amp',
    ):
        self.model_name = model_name
        self.pretrained = pretrained
        self.dataset_name = dataset_name
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.learning_rate = learning_rate
        self.warmup_steps = warmup_steps
        self.output_dir = Path(output_dir)
        self.log_dir = Path(log_dir)
        self.device = device
        self.precision = precision
        
        # Create directories
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize model, tokenizer, and optimizer
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name=model_name,
            pretrained=pretrained,
            device=device
        )
        
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.model = self.model.to(device)
        
        # Initialize optimizer and scheduler
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            betas=(0.9, 0.98),
            eps=1e-6,
            weight_decay=0.2
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=num_epochs,
            eta_min=1e-7
        )
        
        # Gradient scaler for mixed precision
        self.scaler = GradScaler()
        
        # TensorBoard writer
        self.writer = SummaryWriter(log_dir=str(self.log_dir / dataset_name))
        
        # Track best validation loss
        self.best_val_loss = float('inf')
    
    def train_epoch(self, train_loader: DataLoader, epoch: int) -> float:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        progress_bar = tqdm(train_loader, desc=f'Epoch {epoch + 1}/{self.num_epochs}')
        
        for batch in progress_bar:
            images = batch['images'].to(self.device)
            captions = batch['captions']
            
            # Tokenize captions
            text = self.tokenizer(captions).to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            with autocast(enabled=self.precision == 'amp'):
                # Get image and text features
                image_features = self.model.encode_image(images)
                text_features = self.model.encode_text(text)
                
                # Normalize features
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)
                
                # Compute similarity matrix
                logit_scale = self.model.logit_scale.exp()
                logits_per_image = logit_scale * image_features @ text_features.t()
                logits_per_text = logits_per_image.t()
                
                # Create labels
                batch_size = images.size(0)
                labels = torch.arange(batch_size, device=self.device)
                
                # Compute loss
                loss_img = nn.functional.cross_entropy(logits_per_image, labels)
                loss_txt = nn.functional.cross_entropy(logits_per_text, labels)
                loss = (loss_img + loss_txt) / 2
            
            # Backward pass
            if self.precision == 'amp':
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                self.optimizer.step()
            
            # Update learning rate
            self.scheduler.step()
            
            # Update progress
            total_loss += loss.item()
            num_batches += 1
            
            # Update progress bar
            progress_bar.set_postfix({
                'loss': f'{total_loss / num_batches:.4f}',
                'lr': f'{self.optimizer.param_groups[0]["lr"]:.2e}'
            })
        
        return total_loss / num_batches
    
    @torch.no_grad()
    def validate(self, val_loader: DataLoader) -> float:
        """Validate the model"""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        progress_bar = tqdm(val_loader, desc='Validating')
        
        for batch in progress_bar:
            images = batch['images'].to(self.device)
            captions = batch['captions']
            
            # Tokenize captions
            text = self.tokenizer(captions).to(self.device)
            
            # Forward pass
            with autocast(enabled=self.precision == 'amp'):
                # Get image and text features
                image_features = self.model.encode_image(images)
                text_features = self.model.encode_text(text)
                
                # Normalize features
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)
                
                # Compute similarity matrix
                logit_scale = self.model.logit_scale.exp()
                logits_per_image = logit_scale * image_features @ text_features.t()
                logits_per_text = logits_per_image.t()
                
                # Create labels
                batch_size = images.size(0)
                labels = torch.arange(batch_size, device=self.device)
                
                # Compute loss
                loss_img = nn.functional.cross_entropy(logits_per_image, labels)
                loss_txt = nn.functional.cross_entropy(logits_per_text, labels)
                loss = (loss_img + loss_txt) / 2
            
            # Update progress
            total_loss += loss.item()
            num_batches += 1
            
            # Update progress bar
            progress_bar.set_postfix({'val_loss': f'{total_loss / num_batches:.4f}'})
        
        return total_loss / num_batches
    
    def train(self):
        """Train the model"""
        # Create data loaders
        train_dataset = CLIPDataset(dataset_name=self.dataset_name, split='train')
        val_dataset = CLIPDataset(dataset_name=self.dataset_name, split='val')
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True,
            drop_last=True,
            collate_fn=collate_fn
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True,
            drop_last=False,
            collate_fn=collate_fn
        )
        
        # Training loop
        for epoch in range(self.num_epochs):
            # Train for one epoch
            train_loss = self.train_epoch(train_loader, epoch)
            
            # Validate
            val_loss = self.validate(val_loader)
            
            # Log metrics
            self.writer.add_scalar('Loss/train', train_loss, epoch)
            self.writer.add_scalar('Loss/val', val_loss, epoch)
            self.writer.add_scalar('Learning Rate', self.optimizer.param_groups[0]['lr'], epoch)
            
            # Save checkpoint if validation loss improved
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint(epoch, val_loss, is_best=True)
            
            # Save checkpoint every 5 epochs
            if (epoch + 1) % 5 == 0:
                self.save_checkpoint(epoch, val_loss, is_best=False)
            
            print(f'Epoch {epoch + 1}/{self.num_epochs} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')
        
        # Save final model
        self.save_checkpoint(self.num_epochs - 1, self.best_val_loss, is_best=False, is_final=True)
        
        # Close TensorBoard writer
        self.writer.close()
    
    def save_checkpoint(self, epoch: int, val_loss: float, is_best: bool = False, is_final: bool = False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'val_loss': val_loss,
            'config': {
                'model_name': self.model_name,
                'pretrained': self.pretrained,
                'dataset_name': self.dataset_name,
                'batch_size': self.batch_size,
                'learning_rate': self.learning_rate,
                'num_epochs': self.num_epochs,
            }
        }
        
        # Save checkpoint
        if is_best:
            checkpoint_path = self.output_dir / 'checkpoint_best.pt'
        elif is_final:
            checkpoint_path = self.output_dir / 'checkpoint_final.pt'
        else:
            checkpoint_path = self.output_dir / f'checkpoint_epoch_{epoch + 1}.pt'
        
        torch.save(checkpoint, checkpoint_path)
        print(f'Saved checkpoint to {checkpoint_path}')

def main():
    parser = argparse.ArgumentParser(description='Train CLIP model')
    parser.add_argument('--model-name', type=str, default='ViT-B-32',
                        help='CLIP model name (default: ViT-B-32)')
    parser.add_argument('--pretrained', type=str, default='openai',
                        help='Pretrained weights (default: openai)')
    parser.add_argument('--dataset', type=str, default='coco',
                        help='Dataset name (default: coco)')
    parser.add_argument('--data-dir', type=str, default='data',
                        help='Directory containing the dataset (for IU)')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Batch size (default: 32)')
    parser.add_argument('--epochs', type=int, default=10,
                        help='Number of epochs (default: 10)')
    parser.add_argument('--lr', type=float, default=5e-5,
                        help='Learning rate (default: 5e-5)')
    parser.add_argument('--output-dir', type=str, default='outputs/clip',
                        help='Output directory (default: outputs/clip)')
    parser.add_argument('--log-dir', type=str, default='runs/clip',
                        help='Log directory for TensorBoard (default: runs/clip)')
    parser.add_argument('--device', type=str, default='cuda:0',
                        help='Device to use (default: cuda:0)')
    parser.add_argument('--precision', type=str, default='amp',
                        choices=['amp', 'fp32'],
                        help='Precision (default: amp)')
    args = parser.parse_args()

    # Patch CLIPTrainer to pass data_dir to CLIPDataset
    orig_train = CLIPTrainer.train
    def patched_train(self):
        train_dataset = CLIPDataset(dataset_name=self.dataset_name, split='train', data_dir=args.data_dir)
        val_dataset = CLIPDataset(dataset_name=self.dataset_name, split='val', data_dir=args.data_dir)
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True,
            drop_last=True,
            collate_fn=collate_fn
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True,
            drop_last=False,
            collate_fn=collate_fn
        )
        # ...existing code...
        for epoch in range(self.num_epochs):
            train_loss = self.train_epoch(train_loader, epoch)
            val_loss = self.validate(val_loader)
            self.writer.add_scalar('Loss/train', train_loss, epoch)
            self.writer.add_scalar('Loss/val', val_loss, epoch)
            self.writer.add_scalar('Learning Rate', self.optimizer.param_groups[0]['lr'], epoch)
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint(epoch, val_loss, is_best=True)
            if (epoch + 1) % 5 == 0:
                self.save_checkpoint(epoch, val_loss, is_best=False)
            print(f'Epoch {epoch + 1}/{self.num_epochs} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')
        self.save_checkpoint(self.num_epochs - 1, self.best_val_loss, is_best=False, is_final=True)
        self.writer.close()
    CLIPTrainer.train = patched_train

    trainer = CLIPTrainer(
        model_name=args.model_name,
        pretrained=args.pretrained,
        dataset_name=args.dataset,
        batch_size=args.batch_size,
        num_epochs=args.epochs,
        learning_rate=args.lr,
        output_dir=args.output_dir,
        log_dir=args.log_dir,
        device=args.device,
        precision=args.precision
    )

    print('Starting training...')
    print(f'Model: {args.model_name}')
    print(f'Dataset: {args.dataset}')
    print(f'Batch size: {args.batch_size}')
    print(f'Epochs: {args.epochs}')
    print(f'Learning rate: {args.lr}')
    print(f'Device: {args.device}')
    print(f'Precision: {args.precision}')
    print('=' * 50)

    trainer.train()

    print('Training completed!')

if __name__ == '__main__':
    main()
