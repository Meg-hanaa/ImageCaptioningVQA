#!/usr/bin/env python3
"""
LoRA fine-tuning of BLIP-2 on IU X-ray report generation (Kaggle / Colab friendly).

Only small LoRA adapter weights are trained and saved (tens of MB), not the 3.9B-parameter
model. Every epoch is scored on a held-out validation split and only the BEST adapter is kept.

Splits (by patient report UID, so no patient appears in two splits):
  test  = exactly the test set used by scripts/evaluate_all_models.py (never trained on)
  val   = the last `--val-fraction` of the remaining UIDs
  train = everything else

Usage (Kaggle, GPU T4 x1 or P100):
    python scripts/train_lora_iu.py --data-dir /kaggle/input/chest-xrays-indiana-university \\
        --output-dir /kaggle/working/lora_iu_blip2 --epochs 5
Quick smoke test (a few minutes):
    python scripts/train_lora_iu.py --data-dir data/medical/iu --max-train-samples 64 --epochs 1

Use the result:
    set BLIP2_LORA_PATH=outputs\\lora_iu_blip2\\best_adapter      (Windows)
    python scripts/evaluate_all_models.py --models blip2
"""

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from evaluate_all_models import load_iu_test_set  # noqa: E402  (same test split as evaluation)

PROMPT = "Question: Describe the findings in this chest X-ray. Answer:"


# ------------------------------------------------------------------ #
#  Data                                                              #
# ------------------------------------------------------------------ #

def find_image(data_dir: str, fname: str) -> str:
    """IU images are in images/images_normalized/ locally; Kaggle mirrors may differ."""
    for sub in ("images/images_normalized", "images", "images_normalized", ""):
        p = os.path.join(data_dir, sub, fname)
        if os.path.exists(p):
            return p
    return ""


def load_splits(data_dir: str, val_fraction: float, seed: int):
    with open(os.path.join(data_dir, "indiana_reports.csv"), newline="", encoding="utf-8") as f:
        reports = {r["uid"].strip(): r for r in csv.DictReader(f)}
    with open(os.path.join(data_dir, "indiana_projections.csv"), newline="", encoding="utf-8") as f:
        projections = list(csv.DictReader(f))

    test_uids = {s["uid"] for s in load_iu_test_set(data_dir, 0)}

    samples_by_uid: Dict[str, List[dict]] = {}
    for row in projections:
        uid, fname = row["uid"].strip(), row["filename"].strip()
        r = reports.get(uid)
        if r is None:
            continue
        text = " ".join(x for x in ((r.get("findings") or "").strip(),
                                    (r.get("impression") or "").strip()) if x)
        path = find_image(data_dir, fname)
        if text and path:
            samples_by_uid.setdefault(uid, []).append({"image_path": path, "report": text, "uid": uid})

    uids = sorted((u for u in samples_by_uid if u not in test_uids),
                  key=lambda u: int(u) if u.isdigit() else 0)
    n_val = max(1, int(len(uids) * val_fraction))
    val_uids, train_uids = set(uids[-n_val:]), uids[:-n_val]

    train = [s for u in train_uids for s in samples_by_uid[u]]
    val = [s for u in val_uids for s in samples_by_uid[u]]
    random.Random(seed).shuffle(train)
    return train, val, len(test_uids)


class IUReports(Dataset):
    def __init__(self, samples: List[dict]):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        return Image.open(s["image_path"]).convert("RGB"), s["report"]


def make_collate(processor, max_target_len: int):
    def collate(batch):
        images, reports = zip(*batch)
        enc = processor(images=list(images), text=[PROMPT] * len(images),
                        return_tensors="pt", padding=True)
        labels = processor.tokenizer(list(reports), padding="max_length", truncation=True,
                                     max_length=max_target_len, return_tensors="pt").input_ids
        labels[labels == processor.tokenizer.pad_token_id] = -100  # ignore padding in the loss
        enc["labels"] = labels
        return enc
    return collate


# ------------------------------------------------------------------ #
#  Model                                                             #
# ------------------------------------------------------------------ #

def build_model(args):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import Blip2ForConditionalGeneration, Blip2Processor

    processor = Blip2Processor.from_pretrained(args.model_name)
    kwargs = {"low_cpu_mem_usage": True}
    if torch.cuda.is_available() and not args.no_8bit:
        from transformers import BitsAndBytesConfig
        kwargs.update(quantization_config=BitsAndBytesConfig(load_in_8bit=True), device_map={"": 0})
    model = Blip2ForConditionalGeneration.from_pretrained(args.model_name, **kwargs)
    if "quantization_config" in kwargs:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    # LoRA only on the language model's attention ("q"/"v" in T5, "q_proj"/"v_proj" in OPT);
    # the vision encoder and Q-Former stay frozen.
    targets = ["q", "v"] if "t5" in args.model_name.lower() else ["q_proj", "v_proj"]
    config = LoraConfig(r=args.lora_r, lora_alpha=args.lora_r * 2, lora_dropout=0.05,
                        target_modules=r".*language_model.*\.(" + "|".join(targets) + r")$",
                        bias="none")
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    return model, processor


def to_device(batch, model):
    device = next(p.device for p in model.parameters())
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    out = {}
    for k, v in batch.items():
        v = v.to(device)
        out[k] = v.to(dtype) if torch.is_floating_point(v) else v
    return out


@torch.no_grad()
def evaluate(model, loader) -> float:
    model.eval()
    total, n = 0.0, 0
    for batch in loader:
        loss = model(**to_device(batch, model)).loss
        total += loss.item() * batch["labels"].shape[0]
        n += batch["labels"].shape[0]
    model.train()
    return total / max(n, 1)


# ------------------------------------------------------------------ #
#  Main                                                              #
# ------------------------------------------------------------------ #

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(PROJECT_ROOT / "data" / "medical" / "iu"))
    ap.add_argument("--output-dir", default=str(PROJECT_ROOT / "outputs" / "lora_iu_blip2"))
    ap.add_argument("--model-name", default="Salesforce/blip2-flan-t5-xl")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4, help="effective batch = batch-size x grad-accum")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--max-target-len", type=int, default=128)
    ap.add_argument("--val-fraction", type=float, default=0.11, help="~10%% of all reports")
    ap.add_argument("--patience", type=int, default=2, help="stop after N epochs without improvement")
    ap.add_argument("--max-train-samples", type=int, default=0, help="0 = all (use small values to smoke-test)")
    ap.add_argument("--no-8bit", action="store_true", help="load in full precision (CPU tests)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    train, val, n_test_uids = load_splits(args.data_dir, args.val_fraction, args.seed)
    if args.max_train_samples:
        train = train[: args.max_train_samples]
        val = val[: max(8, args.max_train_samples // 4)]
    print(f"train images: {len(train)} | val images: {len(val)} | "
          f"test reports held out: {n_test_uids}")
    if not train or not val:
        sys.exit("No training data found. Check --data-dir (needs indiana_reports.csv, "
                 "indiana_projections.csv and the images).")

    model, processor = build_model(args)
    collate = make_collate(processor, args.max_target_len)
    train_loader = DataLoader(IUReports(train), batch_size=args.batch_size, shuffle=True,
                              collate_fn=collate, num_workers=2)
    val_loader = DataLoader(IUReports(val), batch_size=args.batch_size, shuffle=False,
                            collate_fn=collate, num_workers=2)

    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=max(1, steps_per_epoch * args.epochs), pct_start=0.1)

    history, best_val, bad_epochs = [], float("inf"), 0
    model.train()
    for epoch in range(1, args.epochs + 1):
        t0, running, seen = time.time(), 0.0, 0
        for step, batch in enumerate(train_loader, 1):
            loss = model(**to_device(batch, model)).loss
            (loss / args.grad_accum).backward()
            running += loss.item()
            seen += 1
            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            if step % 50 == 0:
                print(f"  epoch {epoch} step {step}/{len(train_loader)} loss {running / seen:.4f}")

        val_loss = evaluate(model, val_loader)
        train_loss = running / max(seen, 1)
        improved = val_loss < best_val
        history.append({"epoch": epoch, "train_loss": round(train_loss, 4),
                        "val_loss": round(val_loss, 4), "minutes": round((time.time() - t0) / 60, 1),
                        "saved": improved})
        print(f"epoch {epoch}: train {train_loss:.4f} | val {val_loss:.4f}"
              f"{'  <- best, saved' if improved else ''}")

        if improved:
            best_val, bad_epochs = val_loss, 0
            model.save_pretrained(out / "best_adapter")  # LoRA weights only (tens of MB)
        else:
            bad_epochs += 1

        with open(out / "training_log.json", "w") as f:
            json.dump({"args": vars(args), "best_val_loss": round(best_val, 4),
                       "history": history}, f, indent=2)

        if bad_epochs >= args.patience:
            print(f"Validation loss has not improved for {args.patience} epochs: stopping early.")
            break

    print(f"\nBest validation loss {best_val:.4f}. Adapter saved in {out / 'best_adapter'}")


if __name__ == "__main__":
    main()
