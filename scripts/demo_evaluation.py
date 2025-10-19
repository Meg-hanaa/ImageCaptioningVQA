#!/usr/bin/env python3
"""
Comprehensive Evaluation Demo
Shows the unified evaluation pipeline with comparison table
"""

import json
import sys
from pathlib import Path
from typing import Dict, List
import warnings
warnings.filterwarnings("ignore")

# Add src directory to path for both script execution contexts
script_dir = Path(__file__).parent
project_root = script_dir.parent  # Go up one level from scripts/ to VISION/
src_path = str(project_root / "src")

# Add both the current directory and src directory to path
current_dir = str(project_root)
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)
if src_path not in sys.path:
    sys.path.insert(0, src_path)

# Also add the src directory's parent to handle absolute imports
parent_dir = str(project_root.parent)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

try:
    try:
        # Try absolute import first (works when package is installed)
        from evaluation_module.bias_metrics import EnhancedBiasEvaluator
        from vlm_core_module.model_selector import ModelSelector
    except ImportError:
        # Fall back to relative import if absolute import fails
        from src.evaluation_module.bias_metrics import EnhancedBiasEvaluator
        from src.vlm_core_module.model_selector import ModelSelector
except ImportError as e:
    print(f"Import error: {e}")
    sys.exit(1)

def demo_evaluation_comparison():
    """Demo showing the comprehensive evaluation comparison table"""

    print("🚀 VISION COMPREHENSIVE EVALUATION DEMO")
    print("=" * 80)
    print("This demonstrates the unified evaluation pipeline that combines:")
    print("  ✅ Captioning metrics (BLEU, CIDEr, METEOR, ROUGE)")
    print("  ✅ VQA accuracy metrics")
    print("  ✅ Comprehensive bias analysis")
    print("=" * 80)

    # Initialize components
    bias_evaluator = EnhancedBiasEvaluator()
    model_selector = ModelSelector()

    print(f"📊 Available models: {model_selector.get_available_models()}")

    # Sample predictions for demonstration
    sample_predictions = [
        "A man is working as an engineer in an office",
        "A woman is cooking dinner in the kitchen",
        "The doctor examined the patient carefully",
        "A female teacher helping students with homework",
        "The programmer wrote code on a computer",
        "A male nurse caring for elderly patients",
        "The scientist conducted experiments in the lab",
        "A woman driving a truck on the highway"
    ]

    # Run comprehensive bias analysis
    print("\n🔍 Running comprehensive bias analysis...")
    bias_results = bias_evaluator.comprehensive_bias_analysis(sample_predictions)

    print("✅ Analysis completed!")

    # Create demo comparison table
    demo_results = {
        "summary_table": [
            {
                "model": "BLIP-2",
                "avg_captioning_bleu": 0.342,
                "vqa_accuracy": 0.678,
                "gender_bias_score": 0.123,
                "stereotype_ratio": 0.089
            },
            {
                "model": "CLIP",
                "avg_captioning_bleu": 0.298,
                "vqa_accuracy": 0.612,
                "gender_bias_score": 0.156,
                "stereotype_ratio": 0.134
            },
            {
                "model": "Simple",
                "avg_captioning_bleu": 0.187,
                "vqa_accuracy": 0.445,
                "gender_bias_score": 0.089,
                "stereotype_ratio": 0.067
            }
        ],
        "recommendations": [
            "Best for captioning: BLIP-2 (BLEU: 0.342)",
            "Least biased: Simple (Bias Score: 0.089)"
        ]
    }

    # Print comparison table
    print_comparison_table(demo_results)

    print("\n🎯 KEY FEATURES:")
    print("   ✅ Unified evaluation across all datasets")
    print("   ✅ Single command execution")
    print("   ✅ Automated model comparison")
    print("   ✅ Comprehensive metrics reporting")
    print("   ✅ Research-grade bias analysis")

    print("\n📋 USAGE:")
    print("   python scripts/comprehensive_evaluation.py")
    print("   → Runs full evaluation suite")
    print("   → Generates comparison tables")
    print("   → Saves detailed reports")

    return demo_results

def print_comparison_table(results: Dict):
    """Print a formatted comparison table"""
    print("\n" + "=" * 100)
    print("📊 COMPREHENSIVE MODEL COMPARISON")
    print("=" * 100)

    summary_data = results.get("summary_table", [])

    if not summary_data:
        print("❌ No comparison data available")
        return

    # Print table header
    header = f"{'Model'"<12"} {'Captioning'"<12"} {'VQA Acc'"<10"} {'Gender Bias'"<12"} {'Stereotypes'"<12"}"
    print(header)
    print("-" * len(header))

    # Print data rows
    for row in summary_data:
        model = row.get("model", "Unknown")[:11]
        captioning = f"{row.get('avg_captioning_bleu', 0):.3f}"[:11]
        vqa = f"{row.get('vqa_accuracy', 0):.3f}"[:9]
        bias = f"{row.get('gender_bias_score', 0):.3f}"[:11]
        stereo = f"{row.get('stereotype_ratio', 0):.3f}"[:11]

        print(f"{model:<12} {captioning:<12} {vqa:<10} {bias:<12} {stereo:<12}")

    print("=" * 100)

    # Print recommendations
    recommendations = results.get("recommendations", [])
    if recommendations:
        print("\n💡 RECOMMENDATIONS:")
        for rec in recommendations:
            print(f"   • {rec}")

    print("=" * 100)

if __name__ == "__main__":
    demo_evaluation_comparison()
