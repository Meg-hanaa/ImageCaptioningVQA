import os
import torch
import argparse
from pathlib import Path
from typing import Any, cast
from transformers import Blip2ForConditionalGeneration, Blip2Processor

# Import LLaVA if available
try:
    from src.vlm_core_module.llava import LLaVAWrapper
    llava_available = True
except ImportError:
    llava_available = False
from datasets import load_dataset
from torch.utils.data import DataLoader
from tqdm import tqdm
import json
from PIL import Image
import pandas as pd


class ImageCaptioningDataset(torch.utils.data.Dataset):
    def __init__(self, dataset_name, data_dir, split='train', max_length=32, model_type='blip2'):
        self.dataset_name = dataset_name
        self.model_type = model_type
        if model_type == 'llava':
            # LLaVA uses its own processor
            from transformers import AutoProcessor
            self.processor = AutoProcessor.from_pretrained("llava-hf/llava-1.5-7b-hf")
        else:
            self.processor = Blip2Processor.from_pretrained("Salesforce/blip2-opt-2.7b")
        self.max_length = max_length

        if dataset_name == 'coco':
            self.dataset = load_dataset('HuggingFaceM4/COCO', split=split)
        elif dataset_name == 'flickr8k':
            self.dataset = load_dataset('ydshieh/coco_dataset_script', '2014', split=split)
        elif dataset_name == 'mimic_cxr':
            with open(os.path.join(data_dir, f'mimic_cxr_{split}.json'), 'r') as f:
                self.dataset = json.load(f)
        elif dataset_name == 'iu':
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
            samples = []
            images_root = os.path.join(iu_dir, 'images', 'images_normalized')
            for _, row in merged.iterrows():
                img_path = os.path.join(images_root, str(row['filename']))
                report_text = build_report(row)
                if os.path.isfile(img_path) and report_text:
                    samples.append({'image_path': img_path, 'report': report_text})
            samples.sort(key=lambda x: x['image_path'])
            split_idx = int(0.8 * len(samples))
            if split == 'train':
                self.dataset = samples[:split_idx]
            else:
                self.dataset = samples[split_idx:]

    def __len__(self):
        try:
            return len(self.dataset)
        except TypeError:
            return 0

    def __getitem__(self, idx):
        item: Any = self.dataset[idx]
        if self.dataset_name in ['coco', 'flickr8k']:
            image = cast(Any, item['image']).convert('RGB')
            caption_data = item['caption']
            caption = caption_data[0] if isinstance(caption_data, list) else str(caption_data)
        else:
            image = Image.open(str(item['image_path'])).convert('RGB')
            caption = str(item['report'])

        if self.model_type == 'llava':
            # LLaVA expects text prompt and image, returns processor output
            prompt = "Provide a detailed and accurate description of this image, including the main objects, setting, colors, and any notable features."
            inputs = self.processor(text=prompt, images=image, return_tensors="pt")
            # LLaVA does not use labels in the same way as BLIP2
            return {k: v.squeeze() for k, v in inputs.items()}
        else:
            image_inputs = self.processor(images=image, return_tensors="pt")
            tokenizer = cast(Any, self.processor).tokenizer
            text_inputs = tokenizer(
                caption,
                padding="max_length",
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt"
            )
            return {
                'pixel_values': image_inputs['pixel_values'].squeeze(),
                'input_ids': text_inputs['input_ids'].squeeze(),
                'attention_mask': text_inputs['attention_mask'].squeeze(),
                'labels': text_inputs['input_ids'].squeeze()
            }

def train(args):
    os.makedirs(args.output_dir, exist_ok=True)
    model_type = args.model_type
    model_kwargs = {
        'torch_dtype': torch.float16 if torch.cuda.is_available() else torch.float32,
        'device_map': 'auto'
    }
    if args.quantize_4bit:
        from transformers import BitsAndBytesConfig
        model_kwargs['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type='nf4'
        )

    if model_type == 'llava':
        if not llava_available:
            raise ImportError("LLaVA is not available. Please check your installation.")
        model = LLaVAWrapper()
        # LLaVAWrapper loads its own model and processor
    else:
        model = Blip2ForConditionalGeneration.from_pretrained(
            args.model_name_or_path,
            **model_kwargs
        )

    train_dataset = ImageCaptioningDataset(args.dataset, args.data_dir, 'train', model_type=model_type)
    val_dataset = ImageCaptioningDataset(args.dataset, args.data_dir, 'validation', model_type=model_type)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    optimizer = torch.optim.AdamW(model.model.parameters() if model_type == 'llava' else model.parameters(), lr=args.learning_rate)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    def run_validation():
        """Average loss on the validation split (lower is better)."""
        net = model.model if model_type == 'llava' else model
        net.eval()
        total, n = 0.0, 0
        with torch.no_grad():
            for vbatch in val_loader:
                vbatch = {k: v.to(device) for k, v in vbatch.items()}
                if model_type == 'llava':
                    vloss = net(**vbatch, labels=vbatch.get('input_ids', None)).loss
                else:
                    vloss = net(**vbatch).loss
                total += vloss.item()
                n += 1
        net.train()
        return total / max(n, 1)

    best_val = float('inf')
    history = []
    for epoch in range(args.num_epochs):
        model.model.train() if model_type == 'llava' else model.train()
        total_loss = 0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.num_epochs}")
        for batch in progress_bar:
            batch = {k: v.to(device) for k, v in batch.items()}
            if model_type == 'llava':
                # LLaVA: forward pass for captioning
                outputs = model.model(**batch, labels=batch.get('input_ids', None))
                loss = outputs.loss
            else:
                outputs = model(**batch)
                loss = outputs.loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            total_loss += loss.item()
            progress_bar.set_postfix({"loss": f"{loss.item():.4f}"})
        val_loss = run_validation()
        train_loss = total_loss / max(len(train_loader), 1)
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss})
        print(f"Epoch {epoch+1}: train loss {train_loss:.4f} | val loss {val_loss:.4f}")

        # Keep only the best checkpoint (previously every epoch was saved: 2.4 GB each)
        if val_loss < best_val:
            best_val = val_loss
            checkpoint_dir = os.path.join(args.output_dir, "best")
            if model_type == 'llava':
                model.model.save_pretrained(checkpoint_dir)
            else:
                model.save_pretrained(checkpoint_dir)
            print(f"  New best model saved to {checkpoint_dir}")

        with open(os.path.join(args.output_dir, "training_log.json"), "w") as f:
            json.dump({"best_val_loss": best_val, "history": history}, f, indent=2)

def main():
    parser = argparse.ArgumentParser(description="Train BLIP-2 or LLaVA for image captioning")
    parser.add_argument("--dataset", type=str, required=True, 
                        choices=['coco', 'flickr8k', 'mimic_cxr', 'iu'],
                        help="Dataset to use for training")
    parser.add_argument("--data_dir", type=str, default="data",
                        help="Directory containing the dataset")
    parser.add_argument("--model_type", type=str, default="blip2", choices=["blip2", "llava"],
                        help="Model type: blip2 or llava")
    parser.add_argument("--model_name_or_path", type=str, 
                        default="Salesforce/blip2-opt-2.7b",
                        help="Pretrained model name or path (for BLIP-2)")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Directory to save checkpoints")
    parser.add_argument("--num_epochs", type=int, default=10,
                        help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=8,
                        help="Batch size for training")
    parser.add_argument("--learning_rate", type=float, default=5e-5,
                        help="Learning rate")
    parser.add_argument("--quantize_4bit", action="store_true",
                        help="Use 4-bit quantization")
    args = parser.parse_args()
    train(args)

if __name__ == "__main__":
    main()
