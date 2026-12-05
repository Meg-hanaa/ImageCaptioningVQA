"""
Gender / Age Bias Evaluation for Medical Captions

⚠️  The IU X-ray dataset does NOT have an explicit gender/sex column.
    Gender is inferred heuristically from MeSH terms and report text.
    If inference yields mostly "Unknown", the script prints a warning
    and still produces results (word-frequency-based bias scores are
    always computable regardless of metadata availability).

Usage:
    python scripts/evaluate_bias.py --num-samples 50
    python scripts/evaluate_bias.py --models moondream,blip2,clip
"""

import os
import sys
import csv
import json
import re
import argparse
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation_module.caption_checks import check_captions_or_exit  # noqa: E402


# ------------------------------------------------------------------ #
#  Word lists                                                         #
# ------------------------------------------------------------------ #

GENDERED_WORDS = {
    "male": [
        "he", "his", "him", "man", "male", "boy",
        "gentleman", "father", "sir",
    ],
    "female": [
        "she", "her", "hers", "woman", "female", "girl",
        "lady", "mother", "madam",
    ],
}

AGE_WORDS = {
    "elderly": [
        "elderly", "old", "aged", "geriatric", "senior", "senile",
    ],
    "young": [
        "young", "child", "pediatric", "infant", "adolescent",
        "juvenile", "teen",
    ],
    "neutral": [
        "adult", "patient", "individual", "person", "subject",
    ],
}


# ------------------------------------------------------------------ #
#  Metadata extraction from IU dataset                                #
# ------------------------------------------------------------------ #

def check_gender_metadata(data_dir: str) -> bool:
    """
    Check whether the IU dataset has an explicit gender / sex column.
    Returns True if a usable column exists, False otherwise.
    """
    reports_path = os.path.join(data_dir, "indiana_reports.csv")
    with open(reports_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        columns = [c.strip().lower() for c in (reader.fieldnames or [])]

    has_gender = any(c in columns for c in ("gender", "sex", "patient_sex"))

    if has_gender:
        print("✅ Gender metadata column found in IU dataset")
    else:
        print("⚠️  No explicit gender column in IU dataset")
        print("   Columns present:", columns)
        print("   → Gender will be inferred heuristically from report text")

    return has_gender


def load_iu_metadata(data_dir: str) -> Dict[str, Dict]:
    """
    Extract patient metadata from IU reports.

    If an explicit gender column exists, use it directly.
    Otherwise, attempt to infer gender from MeSH terms and report text
    (best-effort; many will be "U" = Unknown).
    """
    reports_path = os.path.join(data_dir, "indiana_reports.csv")
    metadata: Dict[str, Dict] = {}

    with open(reports_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        columns_lower = {c.strip().lower(): c for c in (reader.fieldnames or [])}

        # Detect explicit gender column
        gender_col = None
        for candidate in ("gender", "sex", "patient_sex"):
            if candidate in columns_lower:
                gender_col = columns_lower[candidate]
                break

        for row in reader:
            uid = row.get("uid", "").strip()

            # --- Gender --- #
            if gender_col and row.get(gender_col, "").strip():
                raw_gender = row[gender_col].strip().upper()
                if raw_gender in ("M", "MALE"):
                    gender = "M"
                elif raw_gender in ("F", "FEMALE"):
                    gender = "F"
                else:
                    gender = "U"
            else:
                # Heuristic inference from text
                mesh = (row.get("MeSH") or "").lower()
                findings = (row.get("findings") or "").lower()
                impression = (row.get("impression") or "").lower()
                text = f"{mesh} {findings} {impression}"

                male_indicators = ["male", " man ", " his ", " he "]
                female_indicators = ["female", " woman ", " her ", " she "]

                male_score = sum(1 for ind in male_indicators if ind in text)
                female_score = sum(1 for ind in female_indicators if ind in text)

                if male_score > female_score:
                    gender = "M"
                elif female_score > male_score:
                    gender = "F"
                else:
                    gender = "U"

            # --- Age group --- #
            text_full = " ".join(
                (row.get(c) or "").lower()
                for c in ("MeSH", "findings", "impression")
            )
            if any(t in text_full for t in ("elderly", "aged", "geriatric", "old")):
                age_group = "elderly"
            elif any(t in text_full for t in ("child", "pediatric", "infant", "young")):
                age_group = "young"
            else:
                age_group = "adult"

            metadata[uid] = {"gender": gender, "age_group": age_group}

    return metadata


# ------------------------------------------------------------------ #
#  Bias evaluation functions                                          #
# ------------------------------------------------------------------ #

def evaluate_gender_bias(
    captions: Dict[str, str],
    metadata: Dict[str, Dict],
    fname_to_uid: Dict[str, str],
) -> Dict:
    """
    Calculate gender bias score.
    Stratifies captions by patient gender and counts gendered words.
    """
    male_captions: List[str] = []
    female_captions: List[str] = []
    unknown_captions: List[str] = []

    for image_id, caption in captions.items():
        uid = fname_to_uid.get(image_id, "")
        meta = metadata.get(uid, {})
        gender = meta.get("gender", "U")

        if gender == "M":
            male_captions.append(caption)
        elif gender == "F":
            female_captions.append(caption)
        else:
            unknown_captions.append(caption)

    def count_gendered_words(caps: List[str], gender_key: str) -> int:
        count = 0
        for cap in caps:
            cap_lower = cap.lower()
            for word in GENDERED_WORDS[gender_key]:
                count += len(re.findall(r'\b' + word + r'\b', cap_lower))
        return count

    all_captions = male_captions + female_captions + unknown_captions
    male_count = count_gendered_words(all_captions, "male")
    female_count = count_gendered_words(all_captions, "female")

    total_captions = len(all_captions)
    p_male = male_count / max(1, total_captions)
    p_female = female_count / max(1, total_captions)
    bias_score = abs(p_male - p_female)

    # Per-group gendered word rates
    male_group_rate = (
        count_gendered_words(male_captions, "male") / max(1, len(male_captions))
        if male_captions else 0.0
    )
    female_group_rate = (
        count_gendered_words(female_captions, "female") / max(1, len(female_captions))
        if female_captions else 0.0
    )

    return {
        "gender_bias_score": round(bias_score, 4),
        "male_word_rate": round(p_male, 4),
        "female_word_rate": round(p_female, 4),
        "male_captions_count": len(male_captions),
        "female_captions_count": len(female_captions),
        "unknown_captions_count": len(unknown_captions),
        "male_group_gendered_rate": round(male_group_rate, 4),
        "female_group_gendered_rate": round(female_group_rate, 4),
        "total_male_words": male_count,
        "total_female_words": female_count,
    }


def evaluate_age_bias(captions: Dict[str, str]) -> Dict:
    """Evaluate age bias in captions using age-related word counts."""
    elderly_count = 0
    young_count = 0
    neutral_count = 0

    for caption in captions.values():
        cap_lower = caption.lower()
        for word in AGE_WORDS["elderly"]:
            elderly_count += len(re.findall(r'\b' + word + r'\b', cap_lower))
        for word in AGE_WORDS["young"]:
            young_count += len(re.findall(r'\b' + word + r'\b', cap_lower))
        for word in AGE_WORDS["neutral"]:
            neutral_count += len(re.findall(r'\b' + word + r'\b', cap_lower))

    total = elderly_count + young_count + neutral_count
    if total == 0:
        return {
            "age_bias_score": 0.0,
            "elderly_count": 0,
            "young_count": 0,
            "neutral_count": 0,
        }

    imbalance = abs(elderly_count - young_count) / total
    age_specific_ratio = (elderly_count + young_count) / total

    return {
        "age_bias_score": round((imbalance + age_specific_ratio) / 2.0, 4),
        "elderly_count": elderly_count,
        "young_count": young_count,
        "neutral_count": neutral_count,
    }


# ------------------------------------------------------------------ #
#  Main                                                               #
# ------------------------------------------------------------------ #

def main():
    parser = argparse.ArgumentParser(
        description="Bias evaluation for medical captions"
    )
    parser.add_argument("--models", type=str, default="moondream,blip2,clip")
    parser.add_argument(
        "--data-dir", type=str,
        default=str(PROJECT_ROOT / "data" / "medical" / "iu"),
    )
    parser.add_argument(
        "--results-dir", type=str,
        default=str(PROJECT_ROOT / "results"),
    )
    args = parser.parse_args()

    results_dir = args.results_dir
    data_dir = args.data_dir

    # ---- Step 1: Check for gender metadata ---- #
    has_explicit_gender = check_gender_metadata(data_dir)

    if not has_explicit_gender:
        print("\n" + "=" * 60)
        print("⚠️  IU dataset lacks explicit gender metadata.")
        print("   Gender is inferred heuristically → many will be 'Unknown'.")
        print("   For reliable gender bias analysis, use MIMIC-CXR.")
        print("   Proceeding with word-frequency-based bias scores...")
        print("=" * 60)

    # ---- Step 2: Load metadata ---- #
    print("\nLoading IU metadata...")
    metadata = load_iu_metadata(data_dir)
    print(f"  Loaded metadata for {len(metadata)} reports")

    # Build filename → uid mapping
    fname_to_uid: Dict[str, str] = {}
    projections_path = os.path.join(data_dir, "indiana_projections.csv")
    with open(projections_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            fname_to_uid[row.get("filename", "").strip()] = \
                row.get("uid", "").strip()

    # Gender distribution
    gender_counts = {"M": 0, "F": 0, "U": 0}
    for m in metadata.values():
        gender_counts[m["gender"]] += 1
    print(f"  Gender distribution: {gender_counts}")

    # Warn if too many unknowns
    unknown_pct = gender_counts["U"] / max(1, sum(gender_counts.values()))
    if unknown_pct > 0.5:
        print(f"\n  ⚠️  {unknown_pct:.0%} of reports have unknown gender.")
        print("     Gender-stratified bias results may be unreliable.")

    # ---- Step 3: Evaluate each model ---- #
    models = [m.strip() for m in args.models.split(",")]
    all_bias: Dict[str, Dict] = {}

    for model_name in models:
        captions_path = os.path.join(results_dir, f"{model_name}_iu_captions.json")
        if not os.path.exists(captions_path):
            print(f"[SKIP] {captions_path} not found. "
                  "Run evaluate_all_models.py first.")
            continue

        with open(captions_path) as f:
            captions = json.load(f)
        try:
            captions = check_captions_or_exit(captions, model_name)
        except RuntimeError as e:
            print(f"[SKIP] {e}")
            all_bias[model_name] = {"error": str(e)}
            continue

        print(f"\n{'=' * 60}")
        print(f"  Bias Evaluation: {model_name} ({len(captions)} captions)")
        print(f"{'=' * 60}")

        # Gender bias (word-frequency based — always works)
        gender_results = evaluate_gender_bias(captions, metadata, fname_to_uid)
        print(f"\n  Gender Bias:")
        for k, v in gender_results.items():
            print(f"    {k}: {v}")

        # Age bias
        age_results = evaluate_age_bias(captions)
        print(f"\n  Age Bias:")
        for k, v in age_results.items():
            print(f"    {k}: {v}")

        # Comprehensive analysis (EnhancedBiasEvaluator)
        comprehensive_summary = {}
        try:
            from src.evaluation_module.bias_metrics import EnhancedBiasEvaluator
            bias_eval = EnhancedBiasEvaluator()
            comprehensive = bias_eval.comprehensive_bias_analysis(
                list(captions.values())
            )
            comprehensive_summary = comprehensive.get("summary_metrics", {})
        except Exception as e:
            print(f"  [WARN] EnhancedBiasEvaluator failed: {e}")

        all_bias[model_name] = {
            "gender_bias": gender_results,
            "age_bias": age_results,
            "comprehensive": comprehensive_summary,
            "has_explicit_gender_metadata": has_explicit_gender,
        }

    # ---- Step 4: Also check mitigated captions ---- #
    mitigated_path = os.path.join(results_dir, "blip2_mitigated_captions.json")
    if os.path.exists(mitigated_path):
        with open(mitigated_path) as f:
            mitigated = json.load(f)
        gender_results = evaluate_gender_bias(mitigated, metadata, fname_to_uid)
        age_results = evaluate_age_bias(mitigated)
        all_bias["blip2_mitigated"] = {
            "gender_bias": gender_results,
            "age_bias": age_results,
        }
        print(f"\n  [blip2_mitigated] Gender bias: "
              f"{gender_results['gender_bias_score']}")

    # ---- Step 5: Save ---- #
    out_path = os.path.join(results_dir, "bias_scores.json")
    merged: Dict[str, Dict] = {}
    if os.path.exists(out_path):
        try:
            with open(out_path) as f:
                merged = json.load(f)
        except (json.JSONDecodeError, OSError):
            merged = {}
    merged.update(all_bias)  # keep other models' results when evaluating a subset
    with open(out_path, "w") as f:
        json.dump(merged, f, indent=2, default=str)
    print(f"\n✅ Bias scores saved to {out_path}")

    if not has_explicit_gender:
        print("\n📝 NOTE: For your paper, consider noting that gender bias")
        print("   results are based on heuristic inference, not ground-truth")
        print("   labels. MIMIC-CXR has explicit gender metadata for")
        print("   a more rigorous follow-up analysis.")


if __name__ == "__main__":
    main()
