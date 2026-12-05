import argparse
import sys
from pathlib import Path

# allow `python scripts/train.py` from the project root (makes `src` importable)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from typing import Dict, Any, List

import torch
from torch import nn

from src.data_preprocessing_module.datasets import COCODataset
from src.data_preprocessing_module.dataloaders import build_dataloader
from src.training_module.trainer import Trainer, SchedulerFactory, Logger
from src.evaluation_module.orchestrator import Evaluator


class DummyCaptionModel(nn.Module):
    """A minimal dummy model that returns a zero loss for wiring tests.
    Replace with real task heads (BLIP-2 fine-tuning, etc.).
    """
    def __init__(self):
        super().__init__()

    def forward(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        device = next(self.parameters()).device if any(True for _ in self.parameters()) else torch.device('cpu')
        loss = torch.zeros((), device=device)
        return {"loss": loss}


def run_once(args) -> Dict[str, Any]:
    # Dataset and dataloaders
    train_ds = COCODataset(root=args.train_images, ann_path=args.train_ann)
    val_ds = COCODataset(root=args.val_images, ann_path=args.val_ann)
    train_dl = build_dataloader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_dl = build_dataloader(val_ds, batch_size=args.batch_size, shuffle=False)

    # Model, trainer, scheduler
    model = DummyCaptionModel()
    trainer = Trainer(
        model=model,
        lr=args.lr,
        output_dir=args.output_dir,
        device=args.device,
        max_grad_norm=args.max_grad_norm,
        use_amp=args.amp,
    )

    total_steps = args.epochs * max(1, len(train_dl))
    scheduler = None
    if args.scheduler == 'cosine':
        warmup_steps = int(0.05 * total_steps)
        scheduler = SchedulerFactory.cosine_with_warmup(trainer.optimizer, warmup_steps, total_steps)

    logger = Logger()
    evaluator = Evaluator()

    # Train + simple val loop
    for epoch in range(args.epochs):
        metrics = trainer.train_epoch(train_dl, scheduler=scheduler)
        logger.log({"epoch": epoch, **metrics})

    # Produce dummy validation results compatible with Evaluator
    val_results: List[Dict[str, Any]] = []
    for _ in range(min(50, len(val_ds))):
        val_results.append({
            "task": "caption",
            "reference": "a photo",
            "prediction": "a photo",
            "hallucination": {"should_abstain": False},
        })
    summary = evaluator.summarize(val_results)
    logger.log({"validation": summary})
    return summary


def main():
    parser = argparse.ArgumentParser(description="Training entrypoint with simple grid search")
    parser.add_argument('--train-images', type=str, default=str(Path('data/coco/train2014')))
    parser.add_argument('--train-ann', type=str, default=str(Path('data/coco/annotations/captions_train2014.json')))
    parser.add_argument('--val-images', type=str, default=str(Path('data/coco/train2014')))
    parser.add_argument('--val-ann', type=str, default=str(Path('data/coco/annotations/captions_val2014.json')))
    parser.add_argument('--output-dir', type=str, default=str(Path('checkpoints')))
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--scheduler', type=str, choices=['none', 'cosine'], default='cosine')
    parser.add_argument('--amp', action='store_true')
    parser.add_argument('--max-grad-norm', type=float, default=1.0)

    # Simple grid search options
    parser.add_argument('--grid', action='store_true', help='Run over grids of batch size and lr')
    parser.add_argument('--grid-batch-sizes', type=int, nargs='*', default=[8, 16])
    parser.add_argument('--grid-lrs', type=float, nargs='*', default=[5e-5, 1e-4])

    args = parser.parse_args()

    if not args.grid:
        run_once(args)
        return

    # Grid search over lr and batch size; pick best BLEU-1
    best = {"score": -1.0, "config": None}
    base_args = args
    for bs in args.grid_batch_sizes:
        for lr in args.grid_lrs:
            cfg = argparse.Namespace(**vars(base_args))
            cfg.batch_size = bs
            cfg.lr = lr
            summary = run_once(cfg)
            bleu = summary.get('caption', {}).get('bleu1_mean', 0.0)
            if bleu > best["score"]:
                best = {"score": bleu, "config": {"batch_size": bs, "lr": lr}}
    print({"best_bleu1": best})


if __name__ == '__main__':
    main()


