"""
Focused Medical Evaluation Script
Evaluates a model on IU X-ray and/or MIMIC-CXR datasets with
medical-specific metrics (clinical entity F1, hallucination detection, bias).

Usage:
    python scripts/run_medical_eval.py --dataset iu --model blip2 --num-samples 20
"""

import os
import sys
import json
import argparse
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from PIL import Image
from src.vlm_core_module.model_selector import ModelSelector
from src.evaluation_module.orchestrator import Evaluator
from src.evaluation_module.nlg_metrics import NLGMetricsEvaluator
from src.evaluation_module.bias_metrics import EnhancedBiasEvaluator
from src.knowledge_integration_module.medical_knowledge import MedicalKnowledgeBase


def main():
    parser = argparse.ArgumentParser(description="Run medical image captioning evaluation")
    parser.add_argument("--dataset", type=str, default="iu", choices=["iu", "mimic"])
    parser.add_argument("--model", type=str, default="blip2")
    parser.add_argument("--num-samples", type=int, default=20)
    parser.add_argument("--output-dir", type=str, default="evaluation_results")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load dataset
    print(f"Loading {args.dataset} dataset...")
    if args.dataset == "iu":
        from src.data_preprocessing_module.datasets import IUXrayDataset
        ds = IUXrayDataset(root=str(PROJECT_ROOT / "data" / "medical" / "iu"))
    else:
        from src.data_preprocessing_module.datasets import MIMICCXRDataset
        ds = MIMICCXRDataset(root=str(PROJECT_ROOT / "data" / "medical" / "mimic-cxr"))

    samples = ds.get_samples(args.num_samples)
    if not samples:
        print("No samples loaded. Check your data directory.")
        return

    print(f"Loaded {len(samples)} samples")

    # Initialize model
    print(f"Loading model: {args.model}...")
    model_selector = ModelSelector()
    model_selector.set_model(args.model)

    # Initialize evaluators
    nlg_evaluator = NLGMetricsEvaluator()
    bias_evaluator = EnhancedBiasEvaluator()
    medical_kb = MedicalKnowledgeBase(
        extra_kb_path=str(PROJECT_ROOT / "knowledge_base.json")
    )

    # Generate captions
    print("Generating captions...")
    predictions = []
    references = []
    medical_validity_scores = []
    hallucination_issues_all = []

    for i, sample in enumerate(samples):
        img_path = sample.get("image_path", "")
        ref_captions = sample.get("captions", [])

        if not ref_captions:
            continue

        try:
            if img_path and os.path.exists(img_path):
                img = Image.open(img_path).convert("RGB")
            else:
                img = Image.new("RGB", (224, 224), color="gray")
        except Exception:
            img = Image.new("RGB", (224, 224), color="gray")

        try:
            caption = model_selector.generate_caption(img, model_name=args.model)
        except Exception as e:
            caption = f"[Error: {e}]"

        predictions.append(caption)
        references.append(ref_captions)

        # Medical knowledge validation
        validity = medical_kb.validate_medical_caption(caption)
        medical_validity_scores.append(validity)

        issues = medical_kb.detect_hallucinated_findings(caption)
        if issues:
            hallucination_issues_all.append({"caption": caption[:150], "issues": issues})

        if (i + 1) % 5 == 0:
            print(f"  {i + 1}/{len(samples)} done")

    # Evaluate
    print("Computing metrics...")
    nlg_scores = nlg_evaluator.evaluate_medical(predictions, references)
    bias_results = bias_evaluator.comprehensive_bias_analysis(predictions)

    # Summary
    results = {
        "timestamp": datetime.now().strftime("%Y-%m-%d_%H-%M-%S"),
        "model": args.model,
        "dataset": args.dataset,
        "num_samples": len(predictions),
        "nlg_metrics": nlg_scores,
        "bias_analysis": bias_results.get("summary_metrics", {}),
        "medical_evaluation": {
            "mean_validity_score": (
                sum(medical_validity_scores) / len(medical_validity_scores)
                if medical_validity_scores else 0.0
            ),
            "hallucination_issues_count": len(hallucination_issues_all),
            "issues_sample": hallucination_issues_all[:5],
        },
        "sample_predictions": [
            {"prediction": p, "reference": r[0] if r else ""}
            for p, r in list(zip(predictions, references))[:5]
        ],
    }

    # Save
    out_file = output_dir / f"medical_eval_{args.model}_{args.dataset}_{results['timestamp']}.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2, default=str)

    # Print summary
    print(f"\n{'='*60}")
    print(f"  RESULTS: {args.model} on {args.dataset}")
    print(f"{'='*60}")
    print(f"  Samples evaluated: {len(predictions)}")
    print(f"  NLG Metrics:")
    for k, v in nlg_scores.items():
        print(f"    {k}: {v}")
    print(f"  Bias:")
    for k, v in bias_results.get("summary_metrics", {}).items():
        print(f"    {k}: {v}")
    print(f"  Medical Validity: {results['medical_evaluation']['mean_validity_score']:.3f}")
    print(f"  Hallucination Issues: {results['medical_evaluation']['hallucination_issues_count']}")
    print(f"\n✅ Results saved to: {out_file}")


if __name__ == "__main__":
    main()
