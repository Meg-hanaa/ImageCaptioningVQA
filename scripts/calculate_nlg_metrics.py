"""
Standalone NLG Metrics Evaluation (Script 3)
Calculates BLEU-1/2/3/4, METEOR, ROUGE-L, CIDEr and Clinical-F1 by
loading pre-generated captions from results/<model>_iu_captions.json
and matching them against IU X-ray ground-truth reports.

This is a SEPARATE script from evaluate_all_models.py so you can
re-run metrics without regenerating captions (e.g. after mitigation).

Usage:
    python scripts/calculate_nlg_metrics.py
    python scripts/calculate_nlg_metrics.py --models moondream,blip2,clip
    python scripts/calculate_nlg_metrics.py --models blip2_mitigated   # after mitigation
    python scripts/calculate_nlg_metrics.py --num-samples 100
"""

import os
import sys
import csv
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation_module.nlg_metrics import NLGMetricsEvaluator
from src.evaluation_module.caption_checks import check_captions_or_exit


# ------------------------------------------------------------------ #
#  IU reference loader (mirrors evaluate_chair.py)                   #
# ------------------------------------------------------------------ #

def load_iu_references(data_dir: str) -> Tuple[Dict[str, str], Dict[str, str]]:
    """
    Build uid→reference and filename→uid mappings from IU CSV files.

    Returns:
        uid_to_ref   – {uid: "findings impression"} combined text
        fname_to_uid – {filename: uid}
    """
    reports_path = os.path.join(data_dir, "indiana_reports.csv")
    projections_path = os.path.join(data_dir, "indiana_projections.csv")

    uid_to_ref: Dict[str, str] = {}
    with open(reports_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            uid = row.get("uid", "").strip()
            findings = (row.get("findings") or "").strip()
            impression = (row.get("impression") or "").strip()
            parts = [p for p in [findings, impression] if p]
            uid_to_ref[uid] = " ".join(parts)

    fname_to_uid: Dict[str, str] = {}
    with open(projections_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            fname_to_uid[row.get("filename", "").strip()] = row.get("uid", "").strip()

    return uid_to_ref, fname_to_uid


# ------------------------------------------------------------------ #
#  Per-model evaluation                                               #
# ------------------------------------------------------------------ #

def evaluate_model_nlg(
    model_name: str,
    results_dir: str,
    uid_to_ref: Dict[str, str],
    fname_to_uid: Dict[str, str],
    evaluator: NLGMetricsEvaluator,
    num_samples: int = 0,
) -> Dict:
    """
    Load captions for *model_name* and compute NLG + clinical metrics.

    For the mitigated variant pass model_name='blip2_mitigated' — the
    script will look for blip2_mitigated_captions.json.
    """
    captions_path = os.path.join(results_dir, f"{model_name}_iu_captions.json")
    if not os.path.exists(captions_path):
        print(f"  [SKIP] {captions_path} not found. "
              "Run evaluate_all_models.py (and optionally hallucination_mitigation.py) first.")
        return {}

    with open(captions_path) as f:
        captions: Dict[str, str] = json.load(f)
    try:
        captions = check_captions_or_exit(captions, model_name)
    except RuntimeError as e:
        print(f"  [SKIP] {e}")
        return {"error": str(e)}

    print(f"\n{'=' * 60}")
    print(f"  NLG Evaluation: {model_name} ({len(captions)} captions)")
    print(f"{'=' * 60}")

    # Build aligned predictions / references
    predictions: List[str] = []
    references: List[List[str]] = []
    missing_refs = 0

    items = list(captions.items())
    if 0 < num_samples < len(items):
        items = items[:num_samples]

    for image_id, caption in items:
        uid = fname_to_uid.get(image_id, "")
        ref = uid_to_ref.get(uid, "")

        if not ref:
            missing_refs += 1
            continue  # skip samples with no reference

        predictions.append(caption)
        references.append([ref])  # pycocoevalcap expects list of refs

    if not predictions:
        print(f"  [WARN] No matched predictions for {model_name}.")
        return {}

    if missing_refs:
        print(f"  [WARN] {missing_refs} captions had no reference report — skipped.")

    # Compute metrics
    metrics = evaluator.evaluate_medical(predictions, references)

    print(f"\n  [{model_name}] Results ({len(predictions)} matched samples):")
    for k, v in metrics.items():
        print(f"    {k}: {v}")

    return metrics


# ------------------------------------------------------------------ #
#  Main                                                               #
# ------------------------------------------------------------------ #

def main():
    parser = argparse.ArgumentParser(
        description="Standalone NLG metrics for pre-generated captions"
    )
    parser.add_argument(
        "--models", type=str, default="moondream,blip2,clip",
        help="Comma-separated model names. Use 'blip2_mitigated' after mitigation."
    )
    parser.add_argument(
        "--data-dir", type=str,
        default=str(PROJECT_ROOT / "data" / "medical" / "iu"),
    )
    parser.add_argument(
        "--results-dir", type=str,
        default=str(PROJECT_ROOT / "results"),
    )
    parser.add_argument(
        "--num-samples", type=int, default=0,
        help="Limit to first N captions per model (0 = all)"
    )
    parser.add_argument(
        "--output", type=str, default="",
        help="Override output JSON path (default: results/nlg_metrics.json)"
    )
    args = parser.parse_args()

    results_dir = args.results_dir
    os.makedirs(results_dir, exist_ok=True)

    # Load IU references once
    print("Loading IU reference reports...")
    uid_to_ref, fname_to_uid = load_iu_references(args.data_dir)
    print(f"  {len(uid_to_ref)} reports, {len(fname_to_uid)} projection entries")

    evaluator = NLGMetricsEvaluator()
    models = [m.strip() for m in args.models.split(",")]

    all_metrics: Dict[str, Dict] = {}

    # Load existing metrics so we only overwrite evaluated models
    out_path = args.output or os.path.join(results_dir, "nlg_metrics.json")
    if os.path.exists(out_path):
        with open(out_path) as f:
            all_metrics = json.load(f)
        print(f"  Loaded existing metrics from {out_path}")

    for model_name in models:
        metrics = evaluate_model_nlg(
            model_name=model_name,
            results_dir=results_dir,
            uid_to_ref=uid_to_ref,
            fname_to_uid=fname_to_uid,
            evaluator=evaluator,
            num_samples=args.num_samples,
        )
        if metrics:
            all_metrics[model_name] = metrics

    # Save
    with open(out_path, "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\n✅ NLG metrics saved to {out_path}")

    # Quick comparison table
    if all_metrics:
        print(f"\n{'=' * 75}")
        print("  QUICK COMPARISON")
        print(f"{'=' * 75}")
        header = (f"{'Model':<22} {'BLEU-1':>8} {'BLEU-4':>8} "
                  f"{'METEOR':>8} {'CIDEr':>8} {'Clin-F1':>9}")
        print(header)
        print("-" * 75)
        for model_name, m in all_metrics.items():
            if "error" in m:
                print(f"{model_name:<22} ERROR: {m['error']}")
            else:
                display = {
                    "blip2": "BLIP-2 (Ours)",
                    "clip": "CLIP (Ours)",
                    "llava_med": "LLaVA-Med",
                    "blip2_mitigated": "BLIP-2 + Mitigation",
                }.get(model_name, model_name)
                print(
                    f"{display:<22} "
                    f"{m.get('BLEU_1', 0.0):>8.4f} "
                    f"{m.get('BLEU_4', 0.0):>8.4f} "
                    f"{m.get('METEOR', 0.0):>8.4f} "
                    f"{m.get('CIDEr', 0.0):>8.4f} "
                    f"{m.get('clinical_entity_f1', 0.0):>9.4f}"
                )


if __name__ == "__main__":
    main()
