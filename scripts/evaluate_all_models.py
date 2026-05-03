"""
Evaluate All Models on IU X-ray Test Set
Runs BLIP-2, CLIP, and LLaVA-Med (pretrained) on the IU chest X-ray test split.
Saves per-model captions and computes BLEU, METEOR, CIDEr.

Usage:
    python scripts/evaluate_all_models.py --num-samples 50
    python scripts/evaluate_all_models.py --num-samples 0   # all test samples
"""

import os
import sys
import csv
import json
import argparse
import time
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from PIL import Image


# ------------------------------------------------------------------ #
#  IU X-ray test-set loader (standalone, no pandas dependency)        #
# ------------------------------------------------------------------ #

def load_iu_test_set(data_dir: str, num_samples: int = 0):
    """
    Load IU X-ray test split.  Uses last 10 % of sorted UIDs as test set.

    Returns list of dicts: {image_path, captions, uid, filename, findings, impression}
    """
    reports_path = os.path.join(data_dir, "indiana_reports.csv")
    projections_path = os.path.join(data_dir, "indiana_projections.csv")

    # Read reports
    with open(reports_path, newline="", encoding="utf-8") as f:
        reports = list(csv.DictReader(f))

    # Read projections
    with open(projections_path, newline="", encoding="utf-8") as f:
        projections = list(csv.DictReader(f))

    # uid -> list of image filenames
    uid_to_images = {}
    for row in projections:
        uid = row.get("uid", "").strip()
        fname = row.get("filename", "").strip()
        if uid and fname:
            uid_to_images.setdefault(uid, []).append(fname)

    # Build samples
    samples = []
    for row in reports:
        uid = row.get("uid", "").strip()
        findings = (row.get("findings") or "").strip()
        impression = (row.get("impression") or "").strip()

        caption_parts = []
        if findings:
            caption_parts.append(findings)
        if impression:
            caption_parts.append(impression)
        caption = " ".join(caption_parts)
        if not caption:
            continue

        image_files = uid_to_images.get(uid, [])
        if not image_files:
            continue

        for fname in image_files:
            img_path = os.path.join(data_dir, "images", "images_normalized", fname)
            if not os.path.exists(img_path):
                img_path = os.path.join(data_dir, "images", fname)
            if not os.path.exists(img_path):
                continue

            samples.append({
                "image_path": img_path,
                "captions": [caption],
                "findings": findings,
                "impression": impression,
                "uid": uid,
                "filename": fname,
            })

    # Sort by UID for reproducible splits
    samples.sort(key=lambda s: int(s["uid"]) if s["uid"].isdigit() else 0)
    n = len(samples)
    test_start = int(0.9 * n)
    test_samples = samples[test_start:]

    print(f"IU dataset: {n} total samples, test split: {len(test_samples)}")

    if num_samples > 0 and num_samples < len(test_samples):
        test_samples = test_samples[:num_samples]
        print(f"  Using first {num_samples} test samples")

    return test_samples


# ------------------------------------------------------------------ #
#  Model runners                                                      #
# ------------------------------------------------------------------ #

def run_model(model_name: str, test_samples: list, results_dir: str):
    """Generate captions for all test samples using given model."""
    from src.vlm_core_module.model_selector import ModelSelector

    print(f"\n{'='*60}")
    print(f"  Running model: {model_name}")
    print(f"{'='*60}")

    selector = ModelSelector()
    selector.set_model(model_name)

    captions = {}  # image_id -> caption
    predictions = []  # ordered list for NLG eval
    errors = 0

    for i, sample in enumerate(test_samples):
        img_path = sample["image_path"]
        image_id = sample["filename"]

        try:
            img = Image.open(img_path).convert("RGB")
            caption = selector.generate_caption(img, model_name=model_name)
        except Exception as e:
            caption = f"[Error: {e}]"
            errors += 1

        captions[image_id] = caption
        predictions.append(caption)

        if (i + 1) % 20 == 0 or (i + 1) == len(test_samples):
            print(f"  [{model_name}] {i+1}/{len(test_samples)} done")

    # Save captions JSON
    out_path = os.path.join(results_dir, f"{model_name}_iu_captions.json")
    with open(out_path, "w") as f:
        json.dump(captions, f, indent=2)
    print(f"  Saved {len(captions)} captions to {out_path} ({errors} errors)")

    return predictions


def compute_nlg_metrics(predictions, references, model_name):
    """Compute NLG metrics for a model's predictions."""
    from src.evaluation_module.nlg_metrics import NLGMetricsEvaluator

    evaluator = NLGMetricsEvaluator()
    metrics = evaluator.evaluate_medical(predictions, references)
    print(f"\n  [{model_name}] NLG Metrics:")
    for k, v in metrics.items():
        print(f"    {k}: {v}")
    return metrics


# ------------------------------------------------------------------ #
#  Main                                                               #
# ------------------------------------------------------------------ #

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-samples", type=int, default=50)
    parser.add_argument("--data-dir", type=str, default=str(PROJECT_ROOT / "data" / "medical" / "iu"))
    parser.add_argument("--results-dir", type=str, default=str(PROJECT_ROOT / "results"))
    parser.add_argument("--models", type=str, default="blip2,clip,llava_med")
    args = parser.parse_args()

    results_dir = args.results_dir
    os.makedirs(results_dir, exist_ok=True)

    # Load test set
    test_samples = load_iu_test_set(args.data_dir, args.num_samples)
    if not test_samples:
        print("ERROR: No test samples loaded. Check data directory.")
        return

    # Prepare references (same order as predictions)
    references = [s["captions"] for s in test_samples]

    # Run each model
    models = [m.strip() for m in args.models.split(",")]
    all_metrics = {}

    for model_name in models:
        t0 = time.time()
        try:
            predictions = run_model(model_name, test_samples, results_dir)
            metrics = compute_nlg_metrics(predictions, references, model_name)
            all_metrics[model_name] = metrics
        except Exception as e:
            print(f"  [{model_name}] FAILED: {e}")
            all_metrics[model_name] = {"error": str(e)}
        elapsed = time.time() - t0
        print(f"  [{model_name}] Time: {elapsed:.1f}s")

    # Save combined metrics
    metrics_path = os.path.join(results_dir, "nlg_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\n✅ All metrics saved to {metrics_path}")

    # Print quick comparison
    print(f"\n{'='*70}")
    print("  QUICK COMPARISON")
    print(f"{'='*70}")
    header = f"{'Model':<15} {'BLEU-1':<10} {'BLEU-4':<10} {'METEOR':<10} {'CIDEr':<10} {'Clin-F1':<10}"
    print(header)
    print("-" * 70)
    for model_name, m in all_metrics.items():
        if "error" in m:
            print(f"{model_name:<15} ERROR: {m['error']}")
        else:
            print(f"{model_name:<15} {m.get('BLEU_1','N/A'):<10} {m.get('BLEU_4','N/A'):<10} "
                  f"{m.get('METEOR','N/A'):<10} {m.get('CIDEr','N/A'):<10} "
                  f"{m.get('clinical_entity_f1','N/A'):<10}")


if __name__ == "__main__":
    main()
