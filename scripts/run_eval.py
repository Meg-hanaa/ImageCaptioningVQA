"""
Run Evaluation on IU X-Ray Dataset

Usage:
    python scripts/run_eval.py --image-dir data/iu_xray/images/ --report-dir data/iu_xray/ecgen-radiology/ --format xml --limit 50
"""

import os
import sys
import csv
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from scripts.evaluate import evaluate_dataset


def load_iu_xray_csv(
    image_dir: str = "data/medical/iu/images/images_normalized/",
    reports_csv: str = "data/medical/iu/indiana_reports.csv",
    projections_csv: str = "data/medical/iu/indiana_projections.csv",
    limit: int = 200
) -> list:
    data = []
    uid_to_files = {}
    try:
        with open(projections_csv, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                uid = row['uid'].strip()
                filename = row['filename'].strip()
                projection = row['projection'].strip()
                if projection.lower() == 'frontal':
                    if uid not in uid_to_files:
                        uid_to_files[uid] = []
                    uid_to_files[uid].append(filename)
    except FileNotFoundError:
        print(f"Warning: Projections CSV not found at {projections_csv}")

    with open(reports_csv, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if i >= limit:
                break
            uid = row['uid'].strip()
            findings = row.get('findings', '').strip()
            if not findings:
                continue
            img_path = None
            if uid in uid_to_files and uid_to_files[uid]:
                img_filename = uid_to_files[uid][0]
                img_path = Path(image_dir) / img_filename
            if img_path and img_path.exists():
                data.append({"image_path": str(img_path), "reference": findings})
            else:
                image_dir_path = Path(image_dir)
                if image_dir_path.exists():
                    for img_file in image_dir_path.glob(f"{uid}_*"):
                        img_path = img_file
                        break
                    if img_path:
                        data.append({"image_path": str(img_path), "reference": findings})

    print(f"Loaded {len(data)} IU X-Ray samples (limit: {limit}).")
    return data


def load_iu_xray_xml(
    image_dir: str = "data/iu_xray/images/",
    report_dir: str = "data/iu_xray/ecgen-radiology/",
    limit: int = 200
) -> list:
    data = []
    report_files = sorted(Path(report_dir).glob("*.xml"))[:limit]

    for rf in report_files:
        tree = ET.parse(rf)
        root = tree.getroot()
        findings = ""
        for tag in root.iter("AbstractText"):
            if tag.attrib.get("Label") == "FINDINGS":
                findings = tag.text or ""
                break
        if not findings.strip():
            continue
        img_id = rf.stem
        img_path = Path(image_dir) / f"{img_id}_1.png"
        if not img_path.exists():
            img_path = Path(image_dir) / f"{img_id}_1.jpg"
        if img_path.exists():
            data.append({"image_path": str(img_path), "reference": findings.strip()})

    print(f"Loaded {len(data)} IU X-Ray samples (from {len(report_files)} reports).")
    return data


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--image-dir", type=str, default="data/medical/iu/images/images_normalized/")
    parser.add_argument("--report-dir", type=str, default="data/medical/iu/")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--output", type=str, default="evaluation_results/iu_xray_results.json")
    parser.add_argument("--format", type=str, choices=["csv", "xml"], default="csv")

    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    print("=" * 60)
    print("IU X-RAY EVALUATION")
    print("=" * 60)

    if args.format == "csv":
        reports_csv = os.path.join(args.report_dir, "indiana_reports.csv")
        projections_csv = os.path.join(args.report_dir, "indiana_projections.csv")
        data = load_iu_xray_csv(
            image_dir=args.image_dir,
            reports_csv=reports_csv,
            projections_csv=projections_csv,
            limit=args.limit
        )
    else:
        data = load_iu_xray_xml(
            image_dir=args.image_dir,
            report_dir=args.report_dir,
            limit=args.limit
        )

    if not data:
        print("\nERROR: No data loaded. Please check your dataset paths.")
        sys.exit(1)

    results = evaluate_dataset(data, output_file=args.output)
    print(f"\nEvaluation complete! Results saved to: {args.output}")