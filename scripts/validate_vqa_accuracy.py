"""
VQA Accuracy Validation — IU X-ray Ground Truth
================================================
Answers the question: "How accurate is Moondream2 (or any model) when
asked clinical Yes/No questions about chest X-rays?"

Strategy
--------
For each sampled IU X-ray:
  1. Use the MeSH tags / radiologist findings as ground truth.
  2. Ask the model the same question (e.g. "Is the heart abnormal?").
  3. Map the free-text answer → yes / no.
  4. Compare to ground truth, compute accuracy, sensitivity, specificity.

Usage
-----
  # Quick test — 20 images, "Is the heart abnormal?" question
  python scripts/validate_vqa_accuracy.py

  # Custom question, more samples, specific model
  python scripts/validate_vqa_accuracy.py --question "Are the lungs clear?" --n 100 --model moondream

  # Save results to CSV
  python scripts/validate_vqa_accuracy.py --n 50 --output results/heart_vqa_validation.csv
"""

import argparse
import os
import sys
import random
from pathlib import Path

import pandas as pd
from PIL import Image

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# ── Ground-truth helpers ──────────────────────────────────────────────────────

# Keywords in MeSH / findings that mean "heart IS abnormal"
HEART_ABNORMAL_KEYWORDS = [
    "cardiomegaly", "cardiac enlargement", "enlarged heart",
    "cardiac failure", "heart failure", "pericardial effusion",
    "cardiac contour", "cardiomegaly/mild", "cardiomegaly/moderate",
    "cardiomegaly/borderline", "cardiomegaly/severe",
    "ventricular hypertrophy", "atrial enlargement",
    "enlarged cardiac silhouette",
]

LUNGS_CLEAR_KEYWORDS_ABNORMAL = [
    "pneumonia", "consolidation", "pleural effusion", "atelectasis",
    "opacity", "infiltrate", "edema", "effusion", "pneumothorax",
    "nodule", "mass", "lesion",
]


def get_heart_ground_truth(mesh: str, findings: str) -> str:
    """Return 'yes' if heart is abnormal, 'no' if normal, 'unknown' if unclear."""
    combined = f"{str(mesh).lower()} {str(findings).lower()}"
    for kw in HEART_ABNORMAL_KEYWORDS:
        if kw in combined:
            return "yes"
    # If findings explicitly say cardiac silhouette is normal
    if any(phrase in combined for phrase in [
        "cardiac silhouette and mediastinum size are within normal limits",
        "heart size is normal",
        "cardiac silhouette is normal",
        "heart is normal",
        "normal cardiac",
    ]):
        return "no"
    return "unknown"


def get_lungs_ground_truth(mesh: str, findings: str) -> str:
    """Return 'yes' if lungs are clear, 'no' if abnormal."""
    combined = f"{str(mesh).lower()} {str(findings).lower()}"
    for kw in LUNGS_CLEAR_KEYWORDS_ABNORMAL:
        if kw in combined:
            return "no"    # lungs NOT clear
    if any(phrase in combined for phrase in [
        "lungs are clear", "clear lungs", "no focal consolidation",
        "lungs are clear bilaterally", "no pulmonary edema",
    ]):
        return "yes"       # lungs ARE clear
    return "unknown"


QUESTION_CONFIGS = {
    "heart": {
        "question": "Is the heart abnormal?",
        "gt_func": get_heart_ground_truth,
        "positive_label": "yes",
    },
    "lungs": {
        "question": "Are the lungs clear?",
        "gt_func": get_lungs_ground_truth,
        "positive_label": "yes",
    },
}

# ── Answer normaliser ─────────────────────────────────────────────────────────

def normalise_answer(raw: str) -> str:
    """Map a free-text VLM answer → 'yes', 'no', or 'unknown'."""
    text = raw.lower().strip()
    # Strong yes signals
    if any(t in text for t in ["yes", "correct", "true", "abnormal", "enlarged",
                                "cardiomegaly", "there is", "shows"]):
        # Make sure there is no negation
        if any(t in text for t in ["no, ", "not ", "no evidence", "not abnormal",
                                    "no abnormal", "within normal", "normal"]):
            return "no"
        return "yes"
    if any(t in text for t in ["no", "normal", "clear", "unremarkable",
                                "within normal limits", "false"]):
        return "no"
    return "unknown"


# ── Model loading ─────────────────────────────────────────────────────────────

def load_model(model_name: str):
    if model_name == "moondream":
        from src.vlm_core_module.moondream import MoondreamWrapper
        return MoondreamWrapper()
    elif model_name == "blip2":
        from src.vlm_core_module.blip2 import BLIP2Wrapper
        return BLIP2Wrapper()
    elif model_name == "simple":
        from src.vlm_core_module.simple_analyzer import SimpleAnalyzer
        return SimpleAnalyzer()
    else:
        raise ValueError(f"Unknown model: {model_name}. Choose: moondream, blip2, simple")


# ── Main validation loop ──────────────────────────────────────────────────────

def run_validation(
    model_name: str = "moondream",
    question_key: str = "heart",
    n_samples: int = 20,
    seed: int = 42,
    output: str = None,
):
    random.seed(seed)

    # Load dataset
    reports_path = project_root / "data" / "medical" / "iu" / "indiana_reports.csv"
    proj_path    = project_root / "data" / "medical" / "iu" / "indiana_projections.csv"
    img_dir      = project_root / "data" / "medical" / "iu" / "images" / "images_normalized"

    reports = pd.read_csv(reports_path)
    proj    = pd.read_csv(proj_path)

    # Keep only frontal X-rays (more diagnostically useful)
    frontal = proj[proj["projection"] == "Frontal"].copy()

    # Merge with reports
    merged = frontal.merge(reports, on="uid", how="inner")

    # Derive ground truth
    cfg = QUESTION_CONFIGS[question_key]
    merged["ground_truth"] = merged.apply(
        lambda r: cfg["gt_func"](r["MeSH"], r["findings"]), axis=1
    )

    # Drop unknowns — we can only evaluate where GT is clear
    known = merged[merged["ground_truth"] != "unknown"].copy()
    print(f"Dataset: {len(merged)} frontal X-rays, {len(known)} with clear ground truth")

    # Sample
    if n_samples < len(known):
        sampled = known.sample(n=n_samples, random_state=seed).reset_index(drop=True)
    else:
        sampled = known.reset_index(drop=True)
        print(f"  (Only {len(sampled)} samples available, using all)")

    print(f"\nQuestion : \"{cfg['question']}\"")
    print(f"Model    : {model_name}")
    print(f"Samples  : {len(sampled)}")
    print(f"GT dist  : {sampled['ground_truth'].value_counts().to_dict()}")
    print("-" * 60)

    # Load model
    print(f"\nLoading model: {model_name} ...")
    model = load_model(model_name)

    # Run inference
    records = []
    correct = 0
    skipped = 0

    for idx, row in sampled.iterrows():
        img_path = img_dir / row["filename"]
        if not img_path.exists():
            skipped += 1
            continue

        try:
            image = Image.open(img_path).convert("RGB")
            raw_answer = model.answer_question(image, cfg["question"])
            pred = normalise_answer(raw_answer)
            gt   = row["ground_truth"]
            match = (pred == gt)
            if match:
                correct += 1

            status = "OK" if match else "WRONG"
            print(f"  [{status}] {row['filename'][:30]:<30} GT={gt:<3}  Pred={pred:<3}  Raw: {raw_answer[:60]}")

            records.append({
                "filename":     row["filename"],
                "uid":          row["uid"],
                "ground_truth": gt,
                "raw_answer":   raw_answer,
                "predicted":    pred,
                "correct":      match,
                "MeSH":         row["MeSH"],
                "findings_snippet": str(row["findings"])[:120],
            })

        except Exception as e:
            print(f"  [ERR] {row['filename']}: {e}")
            skipped += 1

    # ── Metrics ──────────────────────────────────────────────────────────────
    evaluated = len(records)
    if evaluated == 0:
        print("\nNo samples evaluated. Check image paths.")
        return

    df = pd.DataFrame(records)
    acc = correct / evaluated

    # Binary metrics (positive = "yes")
    pos_label = cfg["positive_label"]
    tp = ((df["ground_truth"] == pos_label) & (df["predicted"] == pos_label)).sum()
    tn = ((df["ground_truth"] != pos_label) & (df["predicted"] != pos_label)).sum()
    fp = ((df["ground_truth"] != pos_label) & (df["predicted"] == pos_label)).sum()
    fn = ((df["ground_truth"] == pos_label) & (df["predicted"] != pos_label)).sum()

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    specificity = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    ppv = tp / (tp + fp) if (tp + fp) > 0 else float("nan")  # Precision

    unknown_preds = (df["predicted"] == "unknown").sum()

    print("\n" + "=" * 60)
    print("VALIDATION RESULTS")
    print("=" * 60)
    print(f"  Evaluated       : {evaluated}")
    print(f"  Skipped         : {skipped}")
    print(f"  Accuracy        : {acc:.1%}  ({correct}/{evaluated})")
    print(f"  Sensitivity     : {sensitivity:.1%}  (true positive rate)")
    print(f"  Specificity     : {specificity:.1%}  (true negative rate)")
    print(f"  Precision (PPV) : {ppv:.1%}")
    print(f"  Unparseable ans : {unknown_preds}  (model gave unclear answer)")
    print()
    print("  Confusion Matrix:")
    print(f"    TP={tp}  FP={fp}")
    print(f"    FN={fn}  TN={tn}")
    print()

    # Guidance on what the numbers mean
    if acc >= 0.80:
        verdict = "GOOD — model is reasonably reliable for this question on this dataset."
    elif acc >= 0.60:
        verdict = "MODERATE — use with caution; verify against radiology report."
    else:
        verdict = "POOR — do not rely on this model for this question without expert review."
    print(f"  Verdict: {verdict}")
    print("=" * 60)

    # Save
    if output:
        out_path = Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)
        print(f"\nDetailed results saved to: {out_path}")

    return df, {"accuracy": acc, "sensitivity": sensitivity,
                "specificity": specificity, "ppv": ppv}


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Validate VQA accuracy against IU X-ray ground truth")
    parser.add_argument("--model",    default="moondream", choices=["moondream", "blip2", "simple"],
                        help="Model to evaluate (default: moondream)")
    parser.add_argument("--question", default="heart",     choices=list(QUESTION_CONFIGS.keys()),
                        help="Question topic (default: heart)")
    parser.add_argument("--n",        default=20,          type=int,
                        help="Number of images to sample (default: 20)")
    parser.add_argument("--seed",     default=42,          type=int,
                        help="Random seed for reproducibility")
    parser.add_argument("--output",   default=None,
                        help="CSV file to save per-image results")
    args = parser.parse_args()

    run_validation(
        model_name=args.model,
        question_key=args.question,
        n_samples=args.n,
        seed=args.seed,
        output=args.output,
    )


if __name__ == "__main__":
    main()
