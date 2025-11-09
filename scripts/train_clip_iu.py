import os
import argparse

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import pandas as pd
from tqdm import tqdm

import open_clip
from torch.cuda.amp import autocast, GradScaler
from typing import Any, cast


class IUClipDataset(Dataset):
    def __init__(self, data_dir: str, split: str = "train"):
        self.data_dir = data_dir
        iu_dir = os.path.join(data_dir, "iu")
        reports_csv = os.path.join(iu_dir, "indiana_reports.csv")
        projections_csv = os.path.join(iu_dir, "indiana_projections.csv")
        images_root = os.path.join(iu_dir, "images", "images_normalized")

        reports_df = pd.read_csv(reports_csv)
        proj_df = pd.read_csv(projections_csv)
        merged = proj_df.merge(reports_df, on="uid", how="inner")

        def build_report(row):
            imp = str(row.get("impression", "")).strip()
            find = str(row.get("findings", "")).strip()
            if imp and imp.lower() != "nan":
                return imp
            return find

        samples = []
        for _, row in merged.iterrows():
            img_path = os.path.join(images_root, str(row["filename"]))
            report_text = build_report(row)
            if os.path.isfile(img_path) and isinstance(report_text, str) and len(report_text) > 0:
                samples.append({"image_path": img_path, "text": report_text})

        samples.sort(key=lambda x: x["image_path"])
        split_idx = int(0.9 * len(samples))
        if split == "train":
            self.samples = samples[:split_idx]
        else:
            self.samples = samples[split_idx:]

        self._length = len(self.samples)

    def __len__(self):
        return self._length

    def __getitem__(self, idx):
        return self.samples[idx]


class Collate:
    def __init__(self, preprocess, tokenizer):
        self.preprocess = preprocess
        self.tokenizer = tokenizer

    def __call__(self, batch):
        images = []
        texts = []
        for item in batch:
            img = Image.open(item["image_path"]).convert("RGB")
            images.append(self.preprocess(img))
            texts.append(item["text"])
        images = torch.stack(images, dim=0)
        text_tokens = self.tokenizer(texts)
        return {"images": images, "text": text_tokens}


def train(args):
    os.makedirs(args.output_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Create model and transforms
    model, _, preprocess = open_clip.create_model_and_transforms(
        args.model, pretrained=args.pretrained, device=device
    )
    tokenizer = open_clip.get_tokenizer(args.model)

    # Datasets and loaders
    train_ds = IUClipDataset(args.data_dir, split="train")
    val_ds = IUClipDataset(args.data_dir, split="validation")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=Collate(preprocess, tokenizer),
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=Collate(preprocess, tokenizer),
        pin_memory=True,
    )

    model.to(device)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    loss_img = nn.CrossEntropyLoss()
    loss_txt = nn.CrossEntropyLoss()

    scaler = GradScaler(enabled=torch.cuda.is_available())

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")

        for batch in progress:
            images = batch["images"].to(device, non_blocking=True)
            text = batch["text"].to(device)
            batch_size = images.size(0)
            targets = torch.arange(batch_size, device=device)

            optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=torch.cuda.is_available()):
                m = cast(Any, model)
                img_feat = m.encode_image(images)
                txt_feat = m.encode_text(text)
                img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
                txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)
                logit_scale = cast(Any, model).logit_scale.exp()
                logits_per_image = logit_scale * (img_feat @ txt_feat.T)
                logits_per_text = logits_per_image.T
                total_loss = (loss_img(logits_per_image, targets) + loss_txt(logits_per_text, targets)) / 2

            scaler.scale(total_loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += total_loss.item()
            progress.set_postfix({"loss": f"{total_loss.item():.4f}"})

        # simple validation (optional: compute loss)
        model.eval()
        with torch.no_grad():
            val_progress = tqdm(val_loader, desc="Validating", leave=False)
            val_loss_accum = 0.0
            val_steps = 0
            for batch in val_progress:
                images = batch["images"].to(device, non_blocking=True)
                text = batch["text"].to(device)
                bsz = images.size(0)
                targets = torch.arange(bsz, device=device)
                with autocast(enabled=torch.cuda.is_available()):
                    m = cast(Any, model)
                    img_feat = m.encode_image(images)
                    txt_feat = m.encode_text(text)
                    img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
                    txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)
                    logit_scale = cast(Any, model).logit_scale.exp()
                    logits_per_image = logit_scale * (img_feat @ txt_feat.T)
                    logits_per_text = logits_per_image.T
                    vloss = (loss_img(logits_per_image, targets) + loss_txt(logits_per_text, targets)) / 2
                val_loss_accum += vloss.item()
                val_steps += 1
            if val_steps > 0:
                avg_val_loss = val_loss_accum / val_steps
            else:
                avg_val_loss = 0.0
        # Save checkpoint
        ckpt_path = os.path.join(args.output_dir, f"clip_iu_epoch_{epoch}.pt")
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "avg_train_loss": running_loss / max(1, len(train_loader)),
            "avg_val_loss": avg_val_loss,
            "model": args.model,
            "pretrained": args.pretrained,
        }, ckpt_path)
        print(f"Saved checkpoint to {ckpt_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train CLIP (OpenCLIP) on IU X-Ray for contrastive learning")
    parser.add_argument("--data_dir", type=str, default="data/medical", help="Root data dir containing iu/")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save checkpoints")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--model", type=str, default="ViT-B-32")
    parser.add_argument("--pretrained", type=str, default="laion2b_s34b_b79k")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    # Small-batch default for limited VRAM
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
    train(args)
