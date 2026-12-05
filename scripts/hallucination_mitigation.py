"""
Post-Processing Hallucination Mitigation

Two modes (--mode):

  image  (default, a fair method)
      Each positive finding in the generated caption is checked against the
      IMAGE with BioViL-T (chest X-ray image-text model): the finding is kept
      only if the image is more similar to "<finding>" than to "no <finding>".
      Sentences asserting unsupported findings are removed.
      No ground-truth report is used, so this can be reported as a method.

  oracle (upper bound only)
      Removes findings that are absent from the ground-truth REFERENCE report of
      the same test image. The reference is the answer being predicted, so this
      leaks test labels: report it only as an "oracle upper bound", never as
      the proposed method ("Ours").

Pipeline:
  1. Extract (non-negated) medical findings from the generated caption
  2. Decide which findings are unsupported (image grounding or oracle reference)
  3. Remove the sentences that assert unsupported findings
  4. Save mitigated captions and re-evaluate NLG + Medical-CHAIR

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
    load_iu_references,
)
from src.evaluation_module.caption_checks import check_captions_or_exit


# ------------------------------------------------------------------ #
#  Medical-aware hallucination mitigation                             #
# ------------------------------------------------------------------ #

def remove_findings(caption: str, findings: Set[str]) -> str:
    """Remove every sentence of *caption* that positively asserts one of *findings*.

    Whole sentences are dropped (rather than deleting individual words) so the
    result stays grammatical: deleting the word "effusion" from
    "There is a small pleural effusion." would leave "There is a small pleural ."
    Negated sentences ("No pleural effusion.") are kept: they are not claims of
    the finding.
    """
    if not findings:
        return caption
    sentences = re.split(r'(?<=[.!?])\s+', caption.strip())
    kept = [s for s in sentences if not (extract_medical_findings(s) & findings)]
    cleaned = " ".join(kept).strip()
    cleaned = re.sub(r'\s+', ' ', cleaned)
    # Fallback to original if everything was removed
    if not cleaned or len(cleaned) < 5:
        return caption
    return cleaned


def mitigate_hallucinations(caption: str, reference: str) -> str:
    """ORACLE mode: remove findings not present in the ground-truth *reference*.

    Uses test labels - only valid as an upper bound, not as a method.
    """
    hallucinated = extract_medical_findings(caption) - extract_medical_findings(reference)
    return remove_findings(caption, hallucinated)


def unsupported_by_image(image, findings: Set[str], biovil) -> Set[str]:
    """IMAGE mode: findings whose BioViL-T score for "<finding>" is not higher than
    for "no <finding>" are considered unsupported by the image."""
    unsupported: Set[str] = set()
    for finding in findings:
        phrase = MEDICAL_VOCAB.get(finding, [finding.replace("_", " ")])[0]
        scores = biovil.score_findings(image, [phrase, f"no {phrase}"])
        if not scores:
            continue  # scorer unavailable for this finding -> keep it
        if scores.get(phrase, 0.0) <= scores.get(f"no {phrase}", 0.0):
            unsupported.add(finding)
    return unsupported


def mitigate_with_image(caption: str, image_path: str, biovil) -> str:
    from PIL import Image
    findings = extract_medical_findings(caption) - {"normal"}
    if not findings:
        return caption
    image = Image.open(image_path).convert("RGB")
    return remove_findings(caption, unsupported_by_image(image, findings, biovil))


def find_image_path(data_dir: str, image_id: str) -> str:
    for candidate in (os.path.join(data_dir, "images", "images_normalized", image_id),
                      os.path.join(data_dir, "images", image_id)):
        if os.path.exists(candidate):
            return candidate
    return ""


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
        "--mode", choices=["image", "oracle"], default="image",
        help="image = BioViL-T image grounding (fair method, default); "
             "oracle = uses the ground-truth report (upper bound only, leaks test labels)",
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
    try:
        captions = check_captions_or_exit(captions, args.model)
    except RuntimeError as e:
        print(f"ERROR: {e}")
        return

    # Load references
    uid_to_ref, fname_to_uid = load_iu_references(args.data_dir)

    biovil = None
    if args.mode == "image":
        from src.vlm_core_module.biovil import BioViLWrapper
        biovil = BioViLWrapper()
        if not biovil.is_available():
            print("ERROR: --mode image needs BioViL-T (pip install hi-ml-multimodal; first run "
                  f"downloads the weights). Reason: {getattr(biovil, '_failure_reason', '')}")
            return
    else:
        print("WARNING: --mode oracle uses the ground-truth reports of the test images. "
              "Report the result only as an oracle upper bound, not as your method.")

    print(f"Mitigating hallucinations for {args.model} (mode={args.mode})...")
    print(f"  {len(captions)} captions to process")

    mitigated_captions: Dict[str, str] = {}
    changes = 0
    items = list(captions.items())
    if args.num_samples > 0:
        items = items[: args.num_samples]

    for i, (image_id, caption) in enumerate(items):
        uid = fname_to_uid.get(image_id, "")
        reference = uid_to_ref.get(uid, "")

        if args.mode == "oracle":
            cleaned = mitigate_hallucinations(caption, reference) if reference else caption
        else:
            img_path = find_image_path(args.data_dir, image_id)
            cleaned = mitigate_with_image(caption, img_path, biovil) if img_path else caption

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
        metrics["mitigation_mode"] = args.mode
        metrics["num_samples"] = len(predictions)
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
        "mitigation_mode": args.mode,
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
