"""
Comprehensive Experiment Pipeline
Runs BLIP-2 (baseline), LLaVA-Med (base), and LLaVA-Med+RL (ours)
across MS-COCO, IU X-ray, and MIMIC-CXR datasets.
Evaluates with NLG metrics, hallucination scores, bias metrics, and clinical accuracy.

Usage:
    python scripts/run_comprehensive_experiments.py \
        --models blip2,llava_med \
        --datasets coco,iu \
        --num-samples 50 \
        --output-dir evaluation_results
"""

import os
import sys
import json
import argparse
import time
from datetime import datetime
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from PIL import Image
from src.vlm_core_module.model_selector import ModelSelector
from src.evaluation_module.orchestrator import Evaluator
from src.evaluation_module.bias_metrics import EnhancedBiasEvaluator
from src.evaluation_module.nlg_metrics import NLGMetricsEvaluator
from src.knowledge_integration_module.medical_knowledge import MedicalKnowledgeBase
from src.hallucination_mitigation_module.advanced_mitigator import (
    create_advanced_hallucination_mitigator,
)


def load_dataset(name: str, num_samples: int):
    """Load a dataset by name and return samples."""
    if name == "coco":
        from src.data_preprocessing_module.datasets import COCODataset
        ds = COCODataset(
            root=str(PROJECT_ROOT / "data" / "coco" / "val2014"),
            ann_path=str(PROJECT_ROOT / "data" / "coco" / "annotations" / "captions_val2014.json"),
        )
        return ds.get_samples(num_samples)

    elif name == "iu":
        from src.data_preprocessing_module.datasets import IUXrayDataset
        ds = IUXrayDataset(root=str(PROJECT_ROOT / "data" / "medical" / "iu"))
        return ds.get_samples(num_samples)

    elif name == "mimic":
        from src.data_preprocessing_module.datasets import MIMICCXRDataset
        ds = MIMICCXRDataset(root=str(PROJECT_ROOT / "data" / "medical" / "mimic-cxr"))
        return ds.get_samples(num_samples)

    else:
        print(f"[WARN] Unknown dataset: {name}")
        return []


def run_experiment(
    model_selector: ModelSelector,
    model_name: str,
    samples: list,
    dataset_name: str,
    evaluator: Evaluator,
    bias_evaluator: EnhancedBiasEvaluator,
    nlg_evaluator: NLGMetricsEvaluator,
    medical_kb: MedicalKnowledgeBase,
    mitigator,
):
    """Run a single model × dataset experiment."""
    print(f"\n{'='*60}")
    print(f"  Model: {model_name} | Dataset: {dataset_name} | Samples: {len(samples)}")
    print(f"{'='*60}")

    model_selector.set_model(model_name)
    predictions = []
    references = []
    per_sample_results = []

    for i, sample in enumerate(samples):
        img_path = sample.get("image_path", "")
        ref_captions = sample.get("captions", [])

        if not ref_captions:
            continue

        # Load image
        try:
            if img_path and os.path.exists(img_path):
                img = Image.open(img_path).convert("RGB")
            else:
                img = Image.new("RGB", (224, 224), color="gray")
        except Exception as e:
            print(f"  [WARN] Could not load image {img_path}: {e}")
            img = Image.new("RGB", (224, 224), color="gray")

        # Generate caption
        try:
            caption = model_selector.generate_caption(img, model_name=model_name)
        except Exception as e:
            caption = f"[Error: {e}]"

        predictions.append(caption)
        references.append(ref_captions)

        per_sample_results.append({
            "task": "caption",
            "prediction": caption,
            "reference": ref_captions,
            "image_path": img_path,
        })

        if (i + 1) % 10 == 0:
            print(f"  Processed {i + 1}/{len(samples)} samples...")

    if not predictions:
        return {"error": "No predictions generated"}

    # --- Evaluate ---
    print(f"  Evaluating {len(predictions)} predictions...")

    # NLG metrics
    is_medical = dataset_name in ("iu", "mimic")
    if is_medical:
        nlg_scores = nlg_evaluator.evaluate_medical(predictions, references)
    else:
        nlg_scores = nlg_evaluator.evaluate(predictions, references)

    # Bias analysis
    bias_results = bias_evaluator.comprehensive_bias_analysis(predictions)

    # Medical knowledge validation
    medical_scores = []
    hallucination_issues = []
    if is_medical:
        for pred in predictions:
            med_score = medical_kb.validate_medical_caption(pred)
            medical_scores.append(med_score)
            issues = medical_kb.detect_hallucinated_findings(pred)
            if issues:
                hallucination_issues.append({"caption": pred[:100], "issues": issues})

    # Orchestrator summary (for evaluator integration)
    orchestrator_summary = evaluator.summarize(per_sample_results)

    return {
        "model": model_name,
        "dataset": dataset_name,
        "num_samples": len(predictions),
        "nlg_metrics": nlg_scores,
        "bias_analysis": bias_results.get("summary_metrics", {}),
        "medical_knowledge": {
            "mean_validity_score": (
                sum(medical_scores) / len(medical_scores) if medical_scores else None
            ),
            "hallucination_issues_count": len(hallucination_issues),
            "sample_issues": hallucination_issues[:5],
        },
        "orchestrator_summary": orchestrator_summary,
    }


def generate_comparison_table(all_results: list) -> str:
    """Generate a markdown comparison table from results."""
    lines = [
        "| Model | Dataset | BLEU-1 | BLEU-4 | METEOR | ROUGE-L | CIDEr | Clinical F1 | Gender Bias | Age Bias | Med Validity |",
        "|-------|---------|--------|--------|--------|---------|-------|-------------|-------------|----------|--------------|",
    ]

    for r in all_results:
        nlg = r.get("nlg_metrics", {})
        bias = r.get("bias_analysis", {})
        med = r.get("medical_knowledge", {})

        lines.append(
            f"| {r['model']} | {r['dataset']} "
            f"| {nlg.get('BLEU_1', 'N/A')} "
            f"| {nlg.get('BLEU_4', 'N/A')} "
            f"| {nlg.get('METEOR', 'N/A')} "
            f"| {nlg.get('ROUGE_L', 'N/A')} "
            f"| {nlg.get('CIDEr', 'N/A')} "
            f"| {nlg.get('clinical_entity_f1', 'N/A')} "
            f"| {bias.get('gender_bias_score', 'N/A')} "
            f"| {bias.get('age_bias_score', 'N/A')} "
            f"| {med.get('mean_validity_score', 'N/A')} |"
        )

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Run comprehensive evaluation experiments")
    parser.add_argument("--models", type=str, default="blip2", help="Comma-separated model names")
    parser.add_argument("--datasets", type=str, default="iu", help="Comma-separated dataset names")
    parser.add_argument("--num-samples", type=int, default=50, help="Number of samples per dataset")
    parser.add_argument("--output-dir", type=str, default="evaluation_results", help="Output directory")
    args = parser.parse_args()

    models = [m.strip() for m in args.models.split(",")]
    datasets = [d.strip() for d in args.datasets.split(",")]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Initialize components
    print("Initializing components...")
    model_selector = ModelSelector()
    evaluator = Evaluator()
    bias_evaluator = EnhancedBiasEvaluator()
    nlg_evaluator = NLGMetricsEvaluator()
    medical_kb = MedicalKnowledgeBase(
        extra_kb_path=str(PROJECT_ROOT / "knowledge_base.json")
    )
    mitigator = create_advanced_hallucination_mitigator(
        knowledge_base_path=str(PROJECT_ROOT / "knowledge_base.json")
    )

    # Run experiments
    all_results = []
    for dataset_name in datasets:
        print(f"\nLoading dataset: {dataset_name}...")
        samples = load_dataset(dataset_name, args.num_samples)
        if not samples:
            print(f"  [WARN] No samples loaded for {dataset_name}, skipping.")
            continue

        for model_name in models:
            result = run_experiment(
                model_selector, model_name, samples, dataset_name,
                evaluator, bias_evaluator, nlg_evaluator, medical_kb, mitigator,
            )
            all_results.append(result)

    # Save results
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    results_file = output_dir / f"comprehensive_experiment_{timestamp}.json"
    with open(results_file, "w") as f:
        json.dump(
            {
                "timestamp": timestamp,
                "config": {
                    "models": models,
                    "datasets": datasets,
                    "num_samples": args.num_samples,
                },
                "results": all_results,
            },
            f,
            indent=2,
            default=str,
        )
    print(f"\n✅ Results saved to: {results_file}")

    # Print comparison table
    table = generate_comparison_table(all_results)
    print(f"\n{'='*80}")
    print("COMPARISON TABLE")
    print(f"{'='*80}")
    print(table)

    # Save table as markdown
    table_file = output_dir / f"comparison_table_{timestamp}.md"
    with open(table_file, "w") as f:
        f.write(f"# Comprehensive Experiment Results ({timestamp})\n\n")
        f.write(table)
        f.write("\n")
    print(f"\n📊 Table saved to: {table_file}")


if __name__ == "__main__":
    main()
