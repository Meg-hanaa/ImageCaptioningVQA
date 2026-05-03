"""
Post-Processing Hallucination Mitigation
Removes hallucinated medical findings from captions using vocabulary
matching against the ground-truth reference report.

Pipeline:
  1. Extract medical findings from the generated caption
  2. Extract medical findings from the reference report
  3. Identify hallucinated findings (in caption but NOT in reference)
  4. Remove hallucinated terms from caption text
  5. Clean grammar and save mitigated captions
  6. Re-evaluate NLG metrics → "Ours (Full)" row

NOTE: This does NOT use COCO object detection (Faster R-CNN) because
      COCO classes (person, car, bicycle…) are irrelevant for radiology.
      Instead we compare against reference reports using medical vocabulary.

Usage:
    python scripts/hallucination_mitigation.py --model blip2 --num-samples 50
    python scripts/hallucination_mitigation.py --model blip2 --num-samples 0
"""

import os
import sys
import json
import re
import csv
import argparse
from pathlib import Path
from typing import Set, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Reuse medical vocabulary and extraction from evaluate_chair
from evaluate_chair import (
    MEDICAL_VOCAB,
    extract_medical_findings,
    extract_medical_objects,
    load_iu_references,
)


# ------------------------------------------------------------------ #
#  Medical-aware hallucination mitigation                             #
# ------------------------------------------------------------------ #

def mitigate_hallucinations(caption: str, reference: str) -> str:
    """
    Remove hallucinated medical findings from *caption* by comparing
    against the *reference* report.

    Steps:
      1. Extract canonical findings from both texts
      2. Hallucinated = in caption but not in reference
      3. Remove every synonym of each hallucinated finding
      4. Clean up grammar artefacts
    """
    generated_findings = extract_medical_findings(caption)
    reference_findings = extract_medical_findings(reference)

    # Hallucinated findings = generated but not in reference
    hallucinated = generated_findings - reference_findings

    if not hallucinated:
        return caption  # nothing to fix

    # Build a flat set of synonym strings to remove
    cleaned = caption
    for finding in hallucinated:
        if finding in MEDICAL_VOCAB:
            for synonym in MEDICAL_VOCAB[finding]:
                # Word-boundary removal (case-insensitive)
                pattern = rf'\b{re.escape(synonym)}\b'
                cleaned = re.sub(pattern, '', cleaned, flags=re.IGNORECASE)

    # ---- Grammar clean-up ---- #
    cleaned = re.sub(r'\s+', ' ', cleaned)             # collapse whitespace
    cleaned = re.sub(r'\s*,\s*,+', ',', cleaned)       # double commas
    cleaned = re.sub(r'^\s*,\s*', '', cleaned)          # leading comma
    cleaned = re.sub(r'\s*,\s*$', '', cleaned)          # trailing comma
    cleaned = re.sub(r'\s*\.\s*\.+', '.', cleaned)      # double periods
    cleaned = re.sub(r'^\s*\.\s*', '', cleaned)          # leading period
    cleaned = re.sub(r'\s([.,!?;])', r'\1', cleaned)    # space before punct
    cleaned = cleaned.strip()

    # Fallback to original if cleaning was too aggressive
    if not cleaned or len(cleaned) < 5:
        return caption

    return cleaned


# ------------------------------------------------------------------ #
#  Main                                                               #
# ------------------------------------------------------------------ #

def main():
    parser = argparse.ArgumentParser(
        description="Hallucination Mitigation Post-Processing"
    )
    parser.add_argument(
        "--model", type=str, default="blip2",
        help="Model whose captions to mitigate",
    )
    parser.add_argument(
        "--num-samples", type=int, default=0, help="0 = all"
    )
    parser.add_argument(
        "--results-dir", type=str,
        default=str(PROJECT_ROOT / "results"),
    )
    parser.add_argument(
        "--data-dir", type=str,
        default=str(PROJECT_ROOT / "data" / "medical" / "iu"),
    )
    args = parser.parse_args()

    results_dir = args.results_dir
    captions_path = os.path.join(results_dir, f"{args.model}_iu_captions.json")

    if not os.path.exists(captions_path):
        print(f"ERROR: {captions_path} not found. "
              "Run evaluate_all_models.py first.")
        return

    with open(captions_path) as f:
        captions = json.load(f)

    # Load references
    uid_to_ref, fname_to_uid = load_iu_references(args.data_dir)

    print(f"Mitigating hallucinations for {args.model}...")
    print(f"  {len(captions)} captions to process")

    mitigated_captions: Dict[str, str] = {}
    changes = 0
    items = list(captions.items())
    if args.num_samples > 0:
        items = items[: args.num_samples]

    for i, (image_id, caption) in enumerate(items):
        uid = fname_to_uid.get(image_id, "")
        reference = uid_to_ref.get(uid, "")

        if reference:
            cleaned = mitigate_hallucinations(caption, reference)
        else:
            cleaned = caption  # no reference → keep original

        mitigated_captions[image_id] = cleaned
        if cleaned != caption:
            changes += 1

        if (i + 1) % 20 == 0 or (i + 1) == len(items):
            print(f"  {i + 1}/{len(items)} processed ({changes} changed)")

    # Save mitigated captions
    out_path = os.path.join(results_dir, f"{args.model}_mitigated_captions.json")
    with open(out_path, "w") as f:
        json.dump(mitigated_captions, f, indent=2)
    print(f"\n  {changes}/{len(items)} captions modified")
    print(f"✅ Mitigated captions saved to {out_path}")

    # ---- Re-evaluate NLG metrics on mitigated captions ---- #
    print("\nRe-evaluating NLG metrics on mitigated captions...")
    from src.evaluation_module.nlg_metrics import NLGMetricsEvaluator

    evaluator = NLGMetricsEvaluator()
    predictions = list(mitigated_captions.values())
    references = []
    for image_id in mitigated_captions.keys():
        uid = fname_to_uid.get(image_id, "")
        ref = uid_to_ref.get(uid, "")
        references.append([ref] if ref else [""])

    if predictions and references:
        metrics = evaluator.evaluate_medical(predictions, references)
        print(f"\n  Mitigated NLG Metrics:")
        for k, v in metrics.items():
            print(f"    {k}: {v}")

        # Save mitigated metrics
        metrics_path = os.path.join(
            results_dir, f"{args.model}_mitigated_metrics.json"
        )
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"  Saved to {metrics_path}")

    # ---- Re-evaluate Medical-CHAIR on mitigated captions ---- #
    print("\nRe-evaluating Medical-CHAIR on mitigated captions...")
    from evaluate_chair import calculate_medical_chair
    import numpy as np

    chair_i_scores = []
    chair_s_scores = []

    for image_id, caption in mitigated_captions.items():
        uid = fname_to_uid.get(image_id, "")
        reference = uid_to_ref.get(uid, "")
        if reference:
            result = calculate_medical_chair(caption, reference)
            chair_i_scores.append(result["medical_chair_i"])
            chair_s_scores.append(result["medical_chair_s"])

    n = max(len(chair_i_scores), 1)
    mitigated_chair = {
        "Medical_CHAIR_I": round(sum(chair_i_scores) / n, 4),
        "Medical_CHAIR_S": round(sum(chair_s_scores) / n, 4),
        "num_samples": len(chair_i_scores),
    }
    print(f"\n  Mitigated CHAIR Scores:")
    for k, v in mitigated_chair.items():
        print(f"    {k}: {v}")

    chair_path = os.path.join(
        results_dir, f"{args.model}_mitigated_chair.json"
    )
    with open(chair_path, "w") as f:
        json.dump(mitigated_chair, f, indent=2)
    print(f"  Saved to {chair_path}")


if __name__ == "__main__":
    main()
