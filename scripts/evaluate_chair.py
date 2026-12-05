"""
Medical-CHAIR Hallucination Evaluation
Calculates CHAIR_I and CHAIR_S scores using medical vocabulary matching
against reference reports — NOT COCO object detection.

COCO-trained detectors (Faster R-CNN) only recognise 80 general-purpose
classes (person, car, bicycle, …) which are irrelevant for radiology.
Instead we extract medical findings from both the generated caption and
the ground-truth reference report, then flag any generated finding that
does NOT appear in the reference as a hallucination.

Metrics
-------
- Medical_CHAIR_I : fraction of captions containing ≥1 hallucinated finding
- Medical_CHAIR_S : fraction of mentioned findings that are hallucinated
- Entity_Recall   : recall of reference findings in the generated caption
- Entity_Precision : precision of generated findings vs reference
- Validity_Score  : how well the caption uses valid medical terminology
- Contradiction_Rate : fraction of captions with contradictory findings

Usage:
    python scripts/evaluate_chair.py --num-samples 50
    python scripts/evaluate_chair.py --models moondream,blip2,clip
"""

import os
import sys
import json
import csv
import argparse
import re
from pathlib import Path
from typing import Set, Tuple, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation_module.caption_checks import check_captions_or_exit  # noqa: E402


# ------------------------------------------------------------------ #
#  Medical findings vocabulary (RadLex / SNOMED-CT inspired)          #
# ------------------------------------------------------------------ #

MEDICAL_VOCAB: Dict[str, List[str]] = {
    # Cardiac
    "cardiomegaly":   ["cardiomegaly", "enlarged heart", "cardiac enlargement",
                       "enlarged cardiac silhouette"],
    "pericardial_effusion": ["pericardial effusion"],

    # Pulmonary
    "effusion":       ["effusion", "pleural effusion", "fluid"],
    "pneumonia":      ["pneumonia", "infection", "infectious process"],
    "consolidation":  ["consolidation", "airspace opacification",
                       "airspace disease"],
    "atelectasis":    ["atelectasis", "collapse", "volume loss"],
    "edema":          ["edema", "pulmonary edema", "vascular congestion",
                       "cephalization"],
    "pneumothorax":   ["pneumothorax", "collapsed lung"],
    "emphysema":      ["emphysema", "hyperinflation", "copd"],
    "fibrosis":       ["fibrosis", "scarring", "fibrotic"],
    "bronchiectasis": ["bronchiectasis"],

    # Nodules / masses
    "nodule":         ["nodule", "mass", "lesion", "tumor"],

    # Skeletal
    "fracture":       ["fracture", "broken", "break"],
    "degenerative":   ["degenerative", "spondylosis", "arthritis"],

    # Opacities (catch-all)
    "opacity":        ["opacity", "opacities", "infiltrate", "infiltrates",
                       "haziness", "hazy"],

    # Lines / tubes / devices
    "tube":           ["tube", "catheter", "line", "endotracheal",
                       "nasogastric", "chest tube"],
    "device":         ["pacemaker", "device", "implant", "icd", "picc",
                       "port-a-cath", "defibrillator"],

    # Normal / negative
    "normal":         ["normal", "clear", "no acute", "unremarkable",
                       "within normal limits", "no significant"],
}

# Flat list of all medical objects (for quick checks)
MEDICAL_OBJECTS: List[str] = sorted(
    {synonym for synonyms in MEDICAL_VOCAB.values() for synonym in synonyms}
)


# ------------------------------------------------------------------ #
#  Medical entity extraction                                          #
# ------------------------------------------------------------------ #

# Negation cues (NegEx-style). A finding preceded by one of these in the same
# sentence is reported as ABSENT ("no pleural effusion"), so it is not a finding.
_NEGATION_RE = re.compile(
    r"\b(no|not|without|negative for|free of|absence of|absent|resolved|"
    r"clear of|rule out|ruled out|no evidence of|no signs? of)\b"
)
_CLAUSE_BREAK_RE = re.compile(r"[.;:!?]|\bbut\b|\bhowever\b|\bexcept\b")


def _is_negated(text_lower: str, start: int, window_words: int = 6) -> bool:
    """True if a negation cue appears shortly before position *start* in the same clause."""
    prefix = text_lower[:start]
    breaks = list(_CLAUSE_BREAK_RE.finditer(prefix))
    if breaks:
        prefix = prefix[breaks[-1].end():]
    words = prefix.split()[-window_words:]
    return bool(_NEGATION_RE.search(" ".join(words)))


def extract_medical_findings(text: str, ignore_negated: bool = True) -> Set[str]:
    """
    Extract canonical medical findings mentioned in *text* by matching
    against the MEDICAL_VOCAB synonym lists.

    With ignore_negated=True (default), negated mentions such as
    "no pleural effusion" or "without pneumothorax" are NOT counted: radiology
    reports state the absence of findings constantly, and counting those as
    findings inflates hallucination/recall numbers.

    Returns a set of canonical finding names (the dict keys).
    """
    text_lower = text.lower()
    findings: Set[str] = set()

    for finding, synonyms in MEDICAL_VOCAB.items():
        for synonym in synonyms:
            for m in re.finditer(rf"\b{re.escape(synonym)}\b", text_lower):
                if ignore_negated and _is_negated(text_lower, m.start()):
                    continue
                findings.add(finding)
                break
            if finding in findings:
                break  # one positive match per finding is enough

    return findings


def extract_medical_objects(caption: str) -> Set[str]:
    """Extract raw medical terms mentioned in caption (flat list)."""
    mentioned: Set[str] = set()
    caption_lower = caption.lower()
    for obj in MEDICAL_OBJECTS:
        if obj in caption_lower:
            mentioned.add(obj)
    return mentioned


# ------------------------------------------------------------------ #
#  CHAIR calculation (Medical-CHAIR)                                  #
# ------------------------------------------------------------------ #

def calculate_medical_chair(
    generated_caption: str,
    reference_report: str,
) -> Dict:
    """
    Calculate Medical-CHAIR scores.

    Compares canonical findings extracted from *generated_caption* against
    those in *reference_report*.  Any finding present in the caption but
    absent from the reference is counted as a hallucination.

    Returns dict with:
        medical_chair_i      – 1 if any hallucination, else 0
        medical_chair_s      – proportion of generated findings that are hallucinated
        entity_recall        – recall of reference findings
        entity_precision     – precision of generated findings
        hallucinated_findings – list of hallucinated canonical finding names
    """
    generated_findings = extract_medical_findings(generated_caption)
    reference_findings = extract_medical_findings(reference_report)

    if len(generated_findings) == 0:
        return {
            "medical_chair_i": 0,
            "medical_chair_s": 0.0,
            "entity_recall": 0.0 if reference_findings else 1.0,
            "entity_precision": 1.0,
            "hallucinated_findings": [],
        }

    # Hallucinated = generated but NOT in reference
    hallucinated = generated_findings - reference_findings

    chair_s = len(hallucinated) / len(generated_findings)
    chair_i = 1 if hallucinated else 0

    # Entity recall / precision
    if reference_findings:
        recall = len(generated_findings & reference_findings) / len(reference_findings)
    else:
        recall = 1.0

    precision = len(generated_findings & reference_findings) / len(generated_findings)

    return {
        "medical_chair_i": chair_i,
        "medical_chair_s": round(chair_s, 4),
        "entity_recall": round(recall, 4),
        "entity_precision": round(precision, 4),
        "hallucinated_findings": sorted(hallucinated),
    }


# ------------------------------------------------------------------ #
#  Validity & contradiction detection (uses MedicalKnowledgeBase)     #
# ------------------------------------------------------------------ #

def validate_caption(caption: str) -> Tuple[float, List[str]]:
    """
    Validate caption using MedicalKnowledgeBase.
    Returns (validity_score, list_of_contradiction_issues).
    """
    try:
        from src.knowledge_integration_module.medical_knowledge import MedicalKnowledgeBase

        kb = MedicalKnowledgeBase(
            extra_kb_path=str(PROJECT_ROOT / "knowledge_base.json")
        )
        validity = kb.validate_medical_caption(caption)
        issues = kb.detect_hallucinated_findings(caption)
        return validity, issues
    except Exception as e:
        print(f"  [WARN] MedicalKnowledgeBase not available: {e}")
        return 0.5, []


# ------------------------------------------------------------------ #
#  IU dataset helpers                                                 #
# ------------------------------------------------------------------ #

def load_iu_references(data_dir: str) -> Tuple[Dict[str, str], Dict[str, str]]:
    """
    Build uid→reference and filename→uid mappings from the IU CSV files.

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
#  Main evaluation                                                    #
# ------------------------------------------------------------------ #

def main():
    parser = argparse.ArgumentParser(
        description="Medical-CHAIR Hallucination Evaluation"
    )
    parser.add_argument("--num-samples", type=int, default=50)
    parser.add_argument("--models", type=str, default="moondream,blip2,clip")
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
    os.makedirs(results_dir, exist_ok=True)

    # Load IU references
    uid_to_ref, fname_to_uid = load_iu_references(args.data_dir)
    print(f"Loaded {len(uid_to_ref)} reference reports, "
          f"{len(fname_to_uid)} projection entries")

    models = [m.strip() for m in args.models.split(",")]
    all_results: Dict[str, Dict] = {}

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
            all_results[model_name] = {"error": str(e)}
            continue

        print(f"\n{'=' * 60}")
        print(f"  Medical-CHAIR Evaluation: {model_name} "
              f"({len(captions)} captions)")
        print(f"{'=' * 60}")

        # Accumulators
        chair_i_scores: List[int] = []
        chair_s_scores: List[float] = []
        recall_scores: List[float] = []
        precision_scores: List[float] = []
        validity_scores: List[float] = []
        contradiction_count = 0
        hallucination_examples: List[Dict] = []

        items = list(captions.items())
        if 0 < args.num_samples < len(items):
            items = items[: args.num_samples]

        for i, (image_id, caption) in enumerate(items):
            # Look up reference
            uid = fname_to_uid.get(image_id, "")
            reference = uid_to_ref.get(uid, "")

            if not reference:
                continue  # skip samples without a reference

            # Medical-CHAIR
            result = calculate_medical_chair(caption, reference)
            chair_i_scores.append(result["medical_chair_i"])
            chair_s_scores.append(result["medical_chair_s"])
            recall_scores.append(result["entity_recall"])
            precision_scores.append(result["entity_precision"])

            # Collect hallucination examples (first 20)
            if result["hallucinated_findings"] and len(hallucination_examples) < 20:
                hallucination_examples.append({
                    "image_id": image_id,
                    "caption": caption[:200],
                    "reference": reference[:200],
                    "hallucinated": result["hallucinated_findings"],
                })

            # Validity / contradictions
            validity, issues = validate_caption(caption)
            validity_scores.append(validity)
            if issues:
                contradiction_count += 1

            if (i + 1) % 20 == 0 or (i + 1) == len(items):
                print(f"  [{model_name}] {i + 1}/{len(items)} evaluated")

        # Aggregate
        n = max(len(chair_i_scores), 1)

        model_results = {
            "Medical_CHAIR_I": round(sum(chair_i_scores) / n, 4),
            "Medical_CHAIR_S": round(sum(chair_s_scores) / n, 4),
            "Entity_Recall": round(sum(recall_scores) / n, 4),
            "Entity_Precision": round(sum(precision_scores) / n, 4),
            "Medical_Validity": round(sum(validity_scores) / n, 4),
            "Contradiction_Rate": round(contradiction_count / n, 4),
            "num_samples": len(items),
            "hallucination_examples": hallucination_examples[:10],
        }
        all_results[model_name] = model_results

        print(f"\n  [{model_name}] Results:")
        for k, v in model_results.items():
            if k != "hallucination_examples":
                print(f"    {k}: {v}")

    # Save results (merge so evaluating one model doesn't erase the others)
    out_path = os.path.join(results_dir, "chair_scores.json")
    merged: Dict[str, Dict] = {}
    if os.path.exists(out_path):
        try:
            with open(out_path) as f:
                merged = json.load(f)
        except (json.JSONDecodeError, OSError):
            merged = {}
    merged.update(all_results)
    with open(out_path, "w") as f:
        json.dump(merged, f, indent=2, default=str)
    print(f"\n✅ Medical-CHAIR scores saved to {out_path}")


if __name__ == "__main__":
    main()
