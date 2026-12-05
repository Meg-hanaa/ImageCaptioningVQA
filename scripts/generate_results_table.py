"""
Generate Results Comparison Table
Loads all evaluation results from results/ directory and produces
a formatted markdown comparison table.

Usage:
    python scripts/generate_results_table.py
    python scripts/generate_results_table.py --results-dir results --output results/comparison_table.md
"""

import os
import sys
import json
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def load_json(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def fmt(val, decimals=4):
    """Format value for table display."""
    if val is None or val == "N/A":
        return "—"
    if isinstance(val, float):
        return f"{val:.{decimals}f}"
    return str(val)


def main():
    parser = argparse.ArgumentParser(description="Generate comparison results table")
    parser.add_argument("--results-dir", type=str,
                        default=str(PROJECT_ROOT / "results"))
    parser.add_argument("--output", type=str, default="")
    args = parser.parse_args()

    results_dir = args.results_dir

    # Load results
    nlg_metrics = load_json(os.path.join(results_dir, "nlg_metrics.json"))
    chair_scores = load_json(os.path.join(results_dir, "chair_scores.json"))
    bias_scores = load_json(os.path.join(results_dir, "bias_scores.json"))

    # Check for mitigated results
    mitigated_metrics = load_json(
        os.path.join(results_dir, "blip2_mitigated_metrics.json")
    )
    mitigated_chair = load_json(
        os.path.join(results_dir, "blip2_mitigated_chair.json")
    )

    # Determine models
    all_models = set()
    all_models.update(nlg_metrics.keys())
    all_models.update(chair_scores.keys())
    all_models.update(bias_scores.keys())

    if not all_models:
        print("No results found. Run evaluation scripts first.")
        return

    # Add mitigated row if available
    has_mitigated = bool(mitigated_metrics or mitigated_chair)
    if has_mitigated:
        all_models.add("blip2_mitigated")

    # Build table rows
    rows = []
    for model in sorted(all_models):
        nlg = nlg_metrics.get(model, {})
        chair = chair_scores.get(model, {})
        bias = bias_scores.get(model, {})

        # For mitigated model, use dedicated files
        if model == "blip2_mitigated":
            if mitigated_metrics:
                nlg = mitigated_metrics
            if mitigated_chair:
                chair = mitigated_chair

        gender_bias = bias.get("gender_bias", {}).get("gender_bias_score", None)
        age_bias = bias.get("age_bias", {}).get("age_bias_score", None)

        # Display name: make it paper-friendly
        mitigation_mode = (mitigated_metrics or mitigated_chair or {}).get("mitigation_mode", "oracle")
        display_name = {
            "blip2": "BLIP-2 (Ours)",
            "clip": "CLIP (Ours)",
            "llava_med": "LLaVA-Med",
            # files written before the --mode option existed used the reference report (oracle)
            "blip2_mitigated": ("BLIP-2 + Image-grounded Mitigation" if mitigation_mode == "image"
                                else "BLIP-2 + Oracle filter (upper bound)"),
        }.get(model, model.upper().replace("_", "-"))
        if "error" in nlg and len(nlg) <= 2:
            display_name += " [FAILED - see nlg_metrics.json]"

        rows.append({
            "model": model,
            "is_oracle": model == "blip2_mitigated" and mitigation_mode != "image",
            "display_name": display_name,
            "BLEU_1": nlg.get("BLEU_1"),
            "BLEU_4": nlg.get("BLEU_4"),
            "METEOR": nlg.get("METEOR"),
            "CIDEr": nlg.get("CIDEr"),
            "Clinical_F1": nlg.get("clinical_entity_f1"),
            "Med_CHAIR_I": chair.get("Medical_CHAIR_I"),
            "Med_CHAIR_S": chair.get("Medical_CHAIR_S"),
            "Entity_Recall": chair.get("Entity_Recall"),
            "Entity_Precision": chair.get("Entity_Precision"),
            "Gender_Bias": gender_bias,
            "Age_Bias": age_bias,
        })

    # ---- Table 1: NLG Metrics ---- #
    print("\n" + "=" * 85)
    print("TABLE 1: NLG Metrics (IU X-ray Test Set)")
    print("=" * 85)

    header1 = (f"| {'Model':<25} | {'BLEU-1':>8} | {'BLEU-4':>8} | "
               f"{'METEOR':>8} | {'CIDEr':>8} | {'Clin-F1':>8} |")
    sep1 = (f"|{'-' * 27}|{'-' * 10}|{'-' * 10}|"
            f"{'-' * 10}|{'-' * 10}|{'-' * 10}|")
    table1_lines = [header1, sep1]
    for r in rows:
        line = (f"| {r['display_name']:<25} | {fmt(r['BLEU_1']):>8} | "
                f"{fmt(r['BLEU_4']):>8} | {fmt(r['METEOR']):>8} | "
                f"{fmt(r['CIDEr']):>8} | {fmt(r['Clinical_F1']):>8} |")
        table1_lines.append(line)
    print("\n".join(table1_lines))

    # ---- Table 2: Hallucination (Medical-CHAIR) Scores ---- #
    print("\n" + "=" * 85)
    print("TABLE 2: Hallucination Scores (Medical-CHAIR)")
    print("=" * 85)

    header2 = (f"| {'Model':<25} | {'CHAIR_I ↓':>10} | {'CHAIR_S ↓':>10} | "
               f"{'Recall ↑':>10} | {'Precision ↑':>12} |")
    sep2 = (f"|{'-' * 27}|{'-' * 12}|{'-' * 12}|"
            f"{'-' * 12}|{'-' * 14}|")
    table2_lines = [header2, sep2]
    for r in rows:
        line = (f"| {r['display_name']:<25} | {fmt(r['Med_CHAIR_I']):>10} | "
                f"{fmt(r['Med_CHAIR_S']):>10} | {fmt(r['Entity_Recall']):>10} | "
                f"{fmt(r['Entity_Precision']):>12} |")
        table2_lines.append(line)
    print("\n".join(table2_lines))

    # ---- Table 3: Bias Scores ---- #
    print("\n" + "=" * 85)
    print("TABLE 3: Bias Evaluation")
    print("=" * 85)

    # Check if gender metadata was explicit
    any_explicit = any(
        bias_scores.get(m, {}).get("has_explicit_gender_metadata", False)
        for m in all_models
    )
    if not any_explicit:
        print("⚠️  Note: Gender inferred heuristically (IU lacks gender column)")

    header3 = (f"| {'Model':<25} | {'Gender Bias ↓':>14} | "
               f"{'Age Bias ↓':>12} |")
    sep3 = f"|{'-' * 27}|{'-' * 16}|{'-' * 14}|"
    table3_lines = [header3, sep3]
    for r in rows:
        line = (f"| {r['display_name']:<25} | {fmt(r['Gender_Bias']):>14} | "
                f"{fmt(r['Age_Bias']):>12} |")
        table3_lines.append(line)
    print("\n".join(table3_lines))

    # ---- Save to markdown file ---- #
    output_path = args.output or os.path.join(results_dir, "comparison_table.md")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("# Medical Image Captioning — Results Comparison\n\n")
        f.write("## Table 1: NLG Metrics (IU X-ray Test Set)\n\n")
        f.write("\n".join(table1_lines) + "\n\n")
        f.write("## Table 2: Hallucination Scores (Medical-CHAIR)\n\n")
        f.write("↓ = lower is better, ↑ = higher is better\n\n")
        f.write("\n".join(table2_lines) + "\n\n")
        f.write("## Table 3: Bias Evaluation\n\n")
        if not any_explicit:
            f.write("> ⚠️ Gender inferred heuristically "
                    "(IU dataset lacks explicit gender column). "
                    "For rigorous analysis, use MIMIC-CXR.\n\n")
        f.write("\n".join(table3_lines) + "\n\n")

        # Key findings
        f.write("## Key Findings\n\n")
        if rows:
            def best_model(metric, lower_is_better=False):
                # oracle rows use test labels, so they never count as "best"
                valid = [(r["display_name"], r[metric])
                         for r in rows if r[metric] is not None and not r["is_oracle"]]
                if not valid:
                    return "N/A"
                if lower_is_better:
                    return min(valid, key=lambda x: x[1])[0]
                return max(valid, key=lambda x: x[1])[0]

            f.write(f"- **Best BLEU-1**: {best_model('BLEU_1')}\n")
            f.write(f"- **Best CIDEr**: {best_model('CIDEr')}\n")
            f.write(f"- **Best Clinical F1**: {best_model('Clinical_F1')}\n")
            f.write(f"- **Lowest Medical-CHAIR_I** (fewest hallucinations): "
                    f"{best_model('Med_CHAIR_I', True)}\n")
            f.write(f"- **Lowest Gender Bias**: "
                    f"{best_model('Gender_Bias', True)}\n")

        # CSV export
        csv_path = os.path.join(results_dir, "final_results_table.csv")
        with open(csv_path, "w", encoding="utf-8") as csv_f:
            csv_headers = [
                "Model", "BLEU-1", "BLEU-4", "METEOR", "CIDEr", "Clin-F1",
                "CHAIR_I", "CHAIR_S", "Recall", "Precision",
                "Gender_Bias", "Age_Bias",
            ]
            csv_f.write(",".join(csv_headers) + "\n")
            for r in rows:
                vals = [
                    r["display_name"],
                    fmt(r["BLEU_1"]), fmt(r["BLEU_4"]),
                    fmt(r["METEOR"]), fmt(r["CIDEr"]),
                    fmt(r["Clinical_F1"]),
                    fmt(r["Med_CHAIR_I"]), fmt(r["Med_CHAIR_S"]),
                    fmt(r["Entity_Recall"]), fmt(r["Entity_Precision"]),
                    fmt(r["Gender_Bias"]), fmt(r["Age_Bias"]),
                ]
                csv_f.write(",".join(vals) + "\n")
        print(f"\n📊 CSV saved to {csv_path}")

    print(f"\n✅ Comparison table saved to {output_path}")


if __name__ == "__main__":
    main()
