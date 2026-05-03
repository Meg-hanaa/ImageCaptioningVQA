import os
import torch
import argparse
from typing import Any, cast
from transformers import Blip2ForConditionalGeneration, Blip2Processor
from datasets import load_dataset
from torch.utils.data import DataLoader
from tqdm import tqdm
import json
from PIL import Image

class VQADataset(torch.utils.data.Dataset):
    def __init__(self, dataset_name, data_dir, split='train', max_length=64):
        self.dataset_name = dataset_name
        self.processor: Any = Blip2Processor.from_pretrained("Salesforce/blip2-opt-2.7b")
        self.max_length = max_length
        self.data_dir = data_dir
        self.images_root: Any = None
        
        if dataset_name == 'vqa_v2':
            # VQA v2 dataset - using validation split as an example
            self.dataset = load_dataset('HuggingFaceM4/VQAv2', split=split if split != 'train' else 'validation')
        elif dataset_name == 'okvqa':
            # OK-VQA dataset
            self.dataset = load_dataset('Multimodal-Fatima/OK-VQA', split=split)
        elif dataset_name == 'vqa_rad':
            # Load VQA-RAD dataset
            with open(os.path.join(data_dir, 'vqa_rad', f'{split}.json'), 'r') as f:
                self.dataset = json.load(f)
            self.images_root = os.path.join(data_dir, 'vqa_rad', 'images')
        elif dataset_name == 'pathvqa':
            # Load PathVQA dataset from HuggingFace
            # Map split names: train, val, test
            hf_split = 'validation' if split == 'val' else split
            self.dataset = load_dataset('flaviagiammarino/path-vqa', split=hf_split)
        
    def __len__(self):
        try:
            return len(self.dataset)  # type: ignore[reportUnknownArgumentType]
        except TypeError:
            return sum(1 for _ in self.dataset)
        
    def __getitem__(self, idx):
        item = self.dataset[idx]
        
        if self.dataset_name in ['vqa_v2', 'okvqa', 'pathvqa']:
            # HuggingFace datasets with embedded images
            image = cast(Any, item['image']).convert('RGB')
            question = item['question']
            answer = item['answer']
        else:  # VQA-RAD (local JSON + images)
            assert self.images_root is not None
            image_path = os.path.join(self.images_root, str(item['image_name']))
            image = Image.open(image_path).convert('RGB')
            question = item['question']
            answer = item['answer']
        
        # Process inputs
        proc = cast(Any, self.processor)
        inputs = proc(
            images=image,
            text=question,
            padding="max_length",
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length
        )
        
        # Process answer
        labels = proc.tokenizer(
            answer,
            padding="max_length",
            return_tensors="pt",
            max_length=32,
            truncation=True
        ).input_ids
        
        return {
            'pixel_values': inputs['pixel_values'].squeeze(),
            'input_ids': inputs['input_ids'].squeeze(),
            'attention_mask': inputs['attention_mask'].squeeze(),
            'labels': labels.squeeze()
        }

def train(args):
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Initialize model with 4-bit quantization if specified
    model_kwargs: dict[str, Any] = {
        'dtype': torch.float16 if torch.cuda.is_available() else torch.float32,
    }
    
    if args.quantize_4bit:
        from transformers import BitsAndBytesConfig
        model_kwargs['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type='nf4'
        )
    
    model = Blip2ForConditionalGeneration.from_pretrained(
        args.model_name_or_path,
        **model_kwargs
    )
    
    # Load datasets
    train_dataset = VQADataset(args.dataset, args.data_dir, 'train')
    val_dataset = VQADataset(args.dataset, args.data_dir, 'validation')
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Training setup
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cast(Any, model).to(device)
    
    # Training loop
    for epoch in range(args.num_epochs):
        model.train()
        total_loss = 0
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.num_epochs}")
        for batch in progress_bar:
            batch = {k: v.to(device) for k, v in batch.items()}
            m = cast(Any, model)
            outputs = m(**batch)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            total_loss += loss.item()
            
            progress_bar.set_postfix({"loss": f"{loss.item():.4f}"})
        
        # Save checkpoint
        checkpoint_dir = os.path.join(args.output_dir, f"checkpoint-{epoch+1}")
        model.save_pretrained(checkpoint_dir)
        print(f"Saved checkpoint to {checkpoint_dir}")

def main():
    parser = argparse.ArgumentParser(description="Train BLIP-2 for VQA")
    parser.add_argument("--dataset", type=str, required=True, 
                        choices=['vqa_v2', 'okvqa', 'vqa_rad', 'pathvqa'],
                        help="Dataset to use for training")
    parser.add_argument("--data_dir", type=str, default="data",
                        help="Directory containing the dataset")
    parser.add_argument("--model_name_or_path", type=str, 
                        default="Salesforce/blip2-opt-2.7b",
                        help="Pretrained model name or path")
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
