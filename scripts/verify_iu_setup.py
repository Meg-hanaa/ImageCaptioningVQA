"""
IU X-ray Dataset Setup Verification
Run this BEFORE any evaluation script to confirm:
  1. CSV files (indiana_reports.csv, indiana_projections.csv) exist
  2. Images directory is populated
  3. Test split size is correct (~10% of total)
  4. Whether gender metadata is present (determines bias eval mode)
  5. Results directory is ready

Usage:
    python scripts/verify_iu_setup.py
    python scripts/verify_iu_setup.py --data-dir data/medical/iu
"""

import os
import sys
import csv
import json
import argparse
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def check(label: str, passed: bool, detail: str = "") -> bool:
    icon = "[OK]  " if passed else "[FAIL]"
    msg = f"  {icon}  {label}"
    if detail:
        msg += f"  ->  {detail}"
    print(msg)
    return passed


def warn(label: str, detail: str = "") -> None:
    msg = f"  [WARN]  {label}"
    if detail:
        msg += f"  ->  {detail}"
    print(msg)


def main():
    parser = argparse.ArgumentParser(description="Verify IU X-ray dataset setup")
    parser.add_argument(
        "--data-dir", type=str,
        default=str(PROJECT_ROOT / "data" / "medical" / "iu"),
    )
    parser.add_argument(
        "--results-dir", type=str,
        default=str(PROJECT_ROOT / "results"),
    )
    args = parser.parse_args()

    data_dir = args.data_dir
    results_dir = args.results_dir
    all_pass = True

    print("=" * 65)
    print("  IU X-ray Dataset Setup Verification")
    print("=" * 65)

    # -------------------------------------------------------------- #
    # 1. Data directory                                               #
    # -------------------------------------------------------------- #
    print("\n[1] Data directory")
    ok = check("Data directory exists", os.path.isdir(data_dir), data_dir)
    if not ok:
        print(f"\n  HINT: Download IU X-ray from "
              "https://openi.nlm.nih.gov/faq and unzip into:\n"
              f"  {data_dir}")
        all_pass = False

    # -------------------------------------------------------------- #
    # 2. CSV files                                                    #
    # -------------------------------------------------------------- #
    print("\n[2] CSV files")
    reports_path = os.path.join(data_dir, "indiana_reports.csv")
    projections_path = os.path.join(data_dir, "indiana_projections.csv")

    ok_r = check("indiana_reports.csv", os.path.exists(reports_path))
    ok_p = check("indiana_projections.csv", os.path.exists(projections_path))
    if not (ok_r and ok_p):
        all_pass = False

    # -------------------------------------------------------------- #
    # 3. Parse reports                                                #
    # -------------------------------------------------------------- #
    reports = []
    projections = []
    if ok_r and ok_p:
        with open(reports_path, newline="", encoding="utf-8") as f:
            reports = list(csv.DictReader(f))
        with open(projections_path, newline="", encoding="utf-8") as f:
            projections = list(csv.DictReader(f))

        print("\n[3] Dataset contents")
        check("Reports loaded", len(reports) > 0, f"{len(reports)} rows")
        check("Projections loaded", len(projections) > 0, f"{len(projections)} rows")

        # Findings / impression fill rate
        has_findings = sum(1 for r in reports if r.get("findings", "").strip())
        has_impression = sum(1 for r in reports if r.get("impression", "").strip())
        check(
            "Findings field populated",
            has_findings > len(reports) * 0.5,
            f"{has_findings}/{len(reports)}"
        )
        check(
            "Impression field populated",
            has_impression > len(reports) * 0.5,
            f"{has_impression}/{len(reports)}"
        )

        # ----------------------------------------------------------
        # 4. Gender metadata
        # ----------------------------------------------------------
        print("\n[4] Gender metadata")
        cols = [c.strip().lower() for c in (reports[0].keys() if reports else [])]
        has_gender_col = any(c in cols for c in ("gender", "sex", "patient_sex"))

        if has_gender_col:
            check("Explicit gender column present", True, f"columns: {cols}")
        else:
            warn(
                "No explicit gender column found",
                "gender will be inferred heuristically from report text"
            )
            print("     COLUMNS FOUND:", cols)
            print("     -> evaluate_bias.py will still run, but note in your paper")
            print("        that gender labels are heuristic, not ground-truth.")

        # ----------------------------------------------------------
        # 5. Test split size (simulate how evaluate_all_models.py splits)
        # ----------------------------------------------------------
        print("\n[5] Test split estimation")
        uid_to_images = {}
        for row in projections:
            uid = row.get("uid", "").strip()
            fname = row.get("filename", "").strip()
            if uid and fname:
                uid_to_images.setdefault(uid, []).append(fname)

        samples = []
        for row in reports:
            uid = row.get("uid", "").strip()
            findings = (row.get("findings") or "").strip()
            impression = (row.get("impression") or "").strip()
            caption = " ".join(p for p in [findings, impression] if p)
            if not caption:
                continue
            for fname in uid_to_images.get(uid, []):
                samples.append({"uid": uid, "filename": fname})

        samples.sort(key=lambda s: int(s["uid"]) if s["uid"].isdigit() else 0)
        n_total = len(samples)
        n_test = n_total - int(0.9 * n_total)
        check(
            "Total samples after join",
            n_total > 0,
            str(n_total)
        )
        check(
            "Test split size (10%)",
            n_test > 100,
            f"{n_test} samples  (~{100 * n_test / max(1, n_total):.1f}%)"
        )
        if n_test < 100:
            warn("Test split is very small - consider using --num-samples 50 for quick runs")

    # -------------------------------------------------------------- #
    # 6. Images directory                                             #
    # -------------------------------------------------------------- #
    print("\n[6] Images directory")
    images_norm = os.path.join(data_dir, "images", "images_normalized")
    images_flat = os.path.join(data_dir, "images")

    if os.path.isdir(images_norm):
        imgs = [f for f in os.listdir(images_norm)
                if f.lower().endswith((".png", ".jpg", ".dcm"))]
        check("images/images_normalized/ found", True, f"{len(imgs)} image files")
    elif os.path.isdir(images_flat):
        imgs = [f for f in os.listdir(images_flat)
                if f.lower().endswith((".png", ".jpg", ".dcm"))]
        check("images/ (flat) found", True, f"{len(imgs)} image files")
        warn("images/images_normalized/ not found - evaluate_all_models.py will fall back to images/")
    else:
        check("Images directory found", False, "No images directory found")
        print("  HINT: Unzip ecgen-radiology.zip into data/medical/iu/images/")
        all_pass = False

    # -------------------------------------------------------------- #
    # 7. Results directory + pre-generated captions                  #
    # -------------------------------------------------------------- #
    print("\n[7] Results directory and pre-generated captions")
    os.makedirs(results_dir, exist_ok=True)
    check("Results directory ready", True, results_dir)

    expected_files = {
        "blip2_iu_captions.json": "Step 1 - run evaluate_all_models.py first",
        "clip_iu_captions.json": "Step 1 - run evaluate_all_models.py first",
        "llava_med_iu_captions.json": "Step 1 - run evaluate_all_models.py first",
        "nlg_metrics.json": "Step 2 - run calculate_nlg_metrics.py",
        "chair_scores.json": "Step 3 - run evaluate_chair.py",
        "bias_scores.json": "Step 4 - run evaluate_bias.py",
        "blip2_mitigated_captions.json": "Step 5 - run hallucination_mitigation.py",
    }

    any_results = False
    for fname, hint in expected_files.items():
        path = os.path.join(results_dir, fname)
        exists = os.path.exists(path)
        if exists:
            size = os.path.getsize(path)
            check(fname, True, f"{size:,} bytes")
            any_results = True
        else:
            print(f"  [TODO]  {fname}  ->  not yet generated -- {hint}")

    # -------------------------------------------------------------- #
    # Summary                                                         #
    # -------------------------------------------------------------- #
    print("\n" + "=" * 65)
    if all_pass:
        print("  [OK]  All critical checks passed. Ready to run evaluation.")
    else:
        print("  [FAIL]  Some checks failed. Fix the issues above and re-run.")

    print("\n  Suggested execution order:")
    print("    1. python scripts/evaluate_all_models.py   --num-samples 50")
    print("    2. python scripts/calculate_nlg_metrics.py --num-samples 50")
    print("    3. python scripts/evaluate_chair.py        --num-samples 50")
    print("    4. python scripts/evaluate_bias.py")
    print("    5. python scripts/hallucination_mitigation.py --model blip2")
    print("    6. python scripts/generate_results_table.py")
    print("=" * 65)


if __name__ == "__main__":
    main()
