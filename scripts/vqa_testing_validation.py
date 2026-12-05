"""
VQA Testing and Validation Script

Comprehensive testing suite for VQA models:
- Quick smoke tests on sample images
- Validation set evaluation
- Test set evaluation
- Visual analysis of results
- Model comparison

Usage:
    # Quick test on samples
    python scripts/vqa_testing_validation.py --mode quick_test --checkpoint outputs/pathvqa_blip2/checkpoint_epoch_3.pt
    
    # Full validation
    python scripts/vqa_testing_validation.py --mode validation --checkpoint outputs/pathvqa_blip2/checkpoint_epoch_3.pt --dataset pathvqa
    
    # Test set evaluation
    python scripts/vqa_testing_validation.py --mode test --checkpoint outputs/pathvqa_blip2/checkpoint_epoch_3.pt --dataset pathvqa --output test_results.json
    
    # Compare multiple models
    python scripts/vqa_testing_validation.py --mode compare --checkpoints checkpoint1.pt checkpoint2.pt --dataset pathvqa
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
import torch
from PIL import Image
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from scripts.vqa_inference import VQAInference
from scripts.vqa_evaluation import VQAEvaluator, load_test_data


class VQATester:
    """VQA Model Testing and Validation"""
    
    def __init__(self, checkpoint_path: str, model_name: str = 'blip2'):
        """
        Initialize tester
        
        Args:
            checkpoint_path: Path to model checkpoint
            model_name: Model type
        """
        self.checkpoint_path = checkpoint_path
        self.model_name = model_name
        self.inference = VQAInference(
            model_name=model_name,
            checkpoint_path=checkpoint_path
        )
    
    def quick_test(self, test_images: Optional[List[Dict[str, str]]] = None):
        """
        Run quick smoke test on sample images
        
        Args:
            test_images: List of dicts with 'image_path' and 'question' keys
        """
        print("\n" + "="*80)
        print("QUICK SMOKE TEST")
        print("="*80)
        
        # Default test cases if none provided
        if not test_images:
            print("\nNo test images provided. Using placeholder examples.")
            print("To test with real images, provide --test_images_file")
            return
        
        results = []
        for i, item in enumerate(test_images, 1):
            print(f"\n{'─'*80}")
            print(f"Test {i}/{len(test_images)}")
            print(f"{'─'*80}")
            print(f"Image: {item['image_path']}")
            print(f"Question: {item['question']}")
            
            try:
                answer = self.inference.answer_question(
                    item['image_path'],
                    item['question']
                )
                print(f"Answer: {answer}")
                
                if 'ground_truth' in item:
                    print(f"Ground Truth: {item['ground_truth']}")
                    match = VQAEvaluator.normalize_answer(answer) == \
                            VQAEvaluator.normalize_answer(item['ground_truth'])
                    print(f"Match: {'✓' if match else '✗'}")
                
                results.append({
                    'image_path': item['image_path'],
                    'question': item['question'],
                    'answer': answer,
                    'ground_truth': item.get('ground_truth'),
                    'status': 'success'
                })
            
            except Exception as e:
                print(f"ERROR: {e}")
                results.append({
                    'image_path': item['image_path'],
                    'question': item['question'],
                    'answer': None,
                    'ground_truth': item.get('ground_truth'),
                    'status': 'error',
                    'error': str(e)
                })
        
        # Summary
        success = sum(1 for r in results if r['status'] == 'success')
        print(f"\n{'='*80}")
        print(f"Quick Test Summary: {success}/{len(results)} successful")
        print(f"{'='*80}")
        
        return results
    
    def validate(self, dataset_name: str, data_dir: str, max_samples: int = 100):
        """
        Run validation on validation set
        
        Args:
            dataset_name: Dataset name
            data_dir: Data directory
            max_samples: Maximum samples to validate
        """
        print("\n" + "="*80)
        print("VALIDATION SET EVALUATION")
        print("="*80)
        
        # Load validation data
        val_data = load_test_data(dataset_name, data_dir)
        
        if max_samples:
            val_data = val_data[:max_samples]
        
        # Evaluate
        evaluator = VQAEvaluator(self.inference)
        metrics = evaluator.evaluate_dataset(val_data)
        
        # Print report
        evaluator.print_report()
        
        return evaluator, metrics
    
    def test(self, dataset_name: str, data_dir: str, output_file: str):
        """
        Run evaluation on test set
        
        Args:
            dataset_name: Dataset name
            data_dir: Data directory
            output_file: Output file for results
        """
        print("\n" + "="*80)
        print("TEST SET EVALUATION")
        print("="*80)
        
        # Load test data
        test_data = load_test_data(dataset_name, data_dir)
        
        # Evaluate
        evaluator = VQAEvaluator(self.inference)
        metrics = evaluator.evaluate_dataset(test_data)
        
        # Print report
        evaluator.print_report()
        
        # Save results
        evaluator.save_results(output_file)
        
        return evaluator, metrics
    
    def analyze_errors(self, results: List[Dict[str, Any]], top_k: int = 10):
        """
        Analyze common error patterns
        
        Args:
            results: List of evaluation results
            top_k: Number of top errors to show
        """
        print("\n" + "="*80)
        print("ERROR ANALYSIS")
        print("="*80)
        
        incorrect = [r for r in results if not r.get('exact_match', False) and 'error' not in r]
        
        if not incorrect:
            print("\nNo errors to analyze!")
            return
        
        print(f"\nTotal errors: {len(incorrect)}")
        
        # Analyze by question type
        from collections import defaultdict, Counter
        
        errors_by_type = defaultdict(list)
        for r in incorrect:
            qtype = r.get('question_type', 'unknown')
            errors_by_type[qtype].append(r)
        
        print(f"\nErrors by question type:")
        for qtype, errors in sorted(errors_by_type.items(), key=lambda x: len(x[1]), reverse=True):
            print(f"  {qtype}: {len(errors)} errors")
        
        # Common predicted answers (when wrong)
        pred_counter = Counter(r['predicted'] for r in incorrect if r.get('predicted'))
        print(f"\nMost common incorrect predictions:")
        for pred, count in pred_counter.most_common(top_k):
            print(f"  '{pred}': {count} times")
        
        # Show worst F1 scores
        scored = [r for r in incorrect if 'token_f1' in r]
        worst = sorted(scored, key=lambda x: x['token_f1'])[:top_k]
        
        print(f"\nWorst predictions (lowest F1):")
        for i, r in enumerate(worst, 1):
            print(f"\n{i}. F1: {r['token_f1']:.4f}")
            print(f"   Q: {r['question']}")
            print(f"   Pred: {r['predicted']}")
            print(f"   GT: {r['ground_truth']}")


def compare_models(
    checkpoints: List[str],
    dataset_name: str,
    data_dir: str,
    model_names: Optional[List[str]] = None,
    max_samples: int = 100
):
    """
    Compare multiple model checkpoints
    
    Args:
        checkpoints: List of checkpoint paths
        dataset_name: Dataset name
        data_dir: Data directory
        model_names: Optional names for each model
        max_samples: Maximum samples to evaluate
    """
    print("\n" + "="*80)
    print("MODEL COMPARISON")
    print("="*80)
    
    if model_names is None:
        model_names = [f"Model {i+1}" for i in range(len(checkpoints))]
    
    # Load test data once
    test_data_full = load_test_data(dataset_name, data_dir)
    test_data = test_data_full[:max_samples] if max_samples else test_data_full
    
    # Evaluate each model
    all_results = []
    
    for checkpoint, name in zip(checkpoints, model_names):
        print(f"\n{'─'*80}")
        print(f"Evaluating: {name}")
        print(f"Checkpoint: {checkpoint}")
        print(f"{'─'*80}")
        
        inference = VQAInference(model_name='blip2', checkpoint_path=checkpoint)
        evaluator = VQAEvaluator(inference)
        
        metrics = evaluator.evaluate_dataset(test_data)
        
        all_results.append({
            'name': name,
            'checkpoint': checkpoint,
            'metrics': metrics,
            'evaluator': evaluator
        })
    
    # Comparison table
    print("\n" + "="*80)
    print("COMPARISON SUMMARY")
    print("="*80)
    
    comparison_df = pd.DataFrame([
        {
            'Model': r['name'],
            'Exact Match': f"{r['metrics']['exact_match_accuracy']:.4f}",
            'Relaxed Match': f"{r['metrics']['relaxed_match_accuracy']:.4f}",
            'Avg F1': f"{r['metrics']['average_token_f1']:.4f}",
            'Valid Samples': r['metrics']['valid_samples']
        }
        for r in all_results
    ])
    
    print("\n" + comparison_df.to_string(index=False))
    
    # Visualize comparison
    try:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        models = [r['name'] for r in all_results]
        exact_match = [r['metrics']['exact_match_accuracy'] for r in all_results]
        relaxed_match = [r['metrics']['relaxed_match_accuracy'] for r in all_results]
        avg_f1 = [r['metrics']['average_token_f1'] for r in all_results]
        
        axes[0].bar(models, exact_match)
        axes[0].set_title('Exact Match Accuracy')
        axes[0].set_ylabel('Accuracy')
        axes[0].set_ylim([0, 1])
        
        axes[1].bar(models, relaxed_match)
        axes[1].set_title('Relaxed Match Accuracy')
        axes[1].set_ylabel('Accuracy')
        axes[1].set_ylim([0, 1])
        
        axes[2].bar(models, avg_f1)
        axes[2].set_title('Average Token F1')
        axes[2].set_ylabel('F1 Score')
        axes[2].set_ylim([0, 1])
        
        plt.tight_layout()
        
        # Save plot
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        plot_file = f"model_comparison_{timestamp}.png"
        plt.savefig(plot_file, dpi=150, bbox_inches='tight')
        print(f"\n✓ Comparison plot saved to: {plot_file}")
        
    except Exception as e:
        print(f"\nCould not create visualization: {e}")
    
    return all_results


def create_sample_test_file():
    """Create a sample test file for quick testing"""
    sample_file = "sample_vqa_tests.json"
    
    samples = [
        {
            "image_path": "path/to/image1.jpg",
            "question": "What is shown in this image?",
            "ground_truth": "Sample answer"
        },
        {
            "image_path": "path/to/image2.jpg",
            "question": "What color is the object?",
            "ground_truth": "blue"
        }
    ]
    
    with open(sample_file, 'w') as f:
        json.dump(samples, f, indent=2)
    
    print(f"✓ Sample test file created: {sample_file}")
    print("  Edit this file with your actual image paths and questions")


def main():
    parser = argparse.ArgumentParser(description="VQA Testing and Validation Script")
    
    parser.add_argument('--mode', type=str, required=True,
                        choices=['quick_test', 'validation', 'test', 'compare', 'create_sample'],
                        help='Testing mode')
    
    # Model configuration
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to model checkpoint')
    parser.add_argument('--checkpoints', type=str, nargs='+', default=None,
                        help='Multiple checkpoints for comparison')
    parser.add_argument('--model_names', type=str, nargs='+', default=None,
                        help='Names for models in comparison')
    parser.add_argument('--model', type=str, default='blip2',
                        help='Model type')
    
    # Dataset configuration
    parser.add_argument('--dataset', type=str, default='pathvqa',
                        choices=['pathvqa', 'vqa_v2', 'okvqa', 'vqa_rad'],
                        help='Dataset name')
    parser.add_argument('--data_dir', type=str, default='data',
                        help='Data directory')
    parser.add_argument('--test_images_file', type=str, default=None,
                        help='JSON file with test images for quick_test mode')
    
    # Testing parameters
    parser.add_argument('--max_samples', type=int, default=100,
                        help='Maximum samples for validation/testing')
    parser.add_argument('--output', type=str, default=None,
                        help='Output file for results')
    
    args = parser.parse_args()
    
    # Mode: Create sample test file
    if args.mode == 'create_sample':
        create_sample_test_file()
        return
    
    # Mode: Quick test
    if args.mode == 'quick_test':
        if not args.checkpoint:
            print("Error: --checkpoint required for quick_test mode")
            return
        
        tester = VQATester(args.checkpoint, args.model)
        
        # Load test images if provided
        test_images = None
        if args.test_images_file:
            with open(args.test_images_file, 'r') as f:
                test_images = json.load(f)
        
        tester.quick_test(test_images)
    
    # Mode: Validation
    elif args.mode == 'validation':
        if not args.checkpoint:
            print("Error: --checkpoint required for validation mode")
            return
        
        tester = VQATester(args.checkpoint, args.model)
        evaluator, metrics = tester.validate(args.dataset, args.data_dir, args.max_samples)
        
        # Analyze errors
        tester.analyze_errors(evaluator.results)
        
        # Save if output specified
        if args.output:
            evaluator.save_results(args.output)
    
    # Mode: Test
    elif args.mode == 'test':
        if not args.checkpoint:
            print("Error: --checkpoint required for test mode")
            return
        
        output_file = args.output or f"test_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        tester = VQATester(args.checkpoint, args.model)
        evaluator, metrics = tester.test(args.dataset, args.data_dir, output_file)
        
        # Analyze errors
        tester.analyze_errors(evaluator.results)
    
    # Mode: Compare models
    elif args.mode == 'compare':
        if not args.checkpoints:
            print("Error: --checkpoints required for compare mode")
            return
        
        compare_models(
            args.checkpoints,
            args.dataset,
            args.data_dir,
            model_names=args.model_names,
            max_samples=args.max_samples
        )
    
    print("\n✓ Testing complete!")


if __name__ == "__main__":
    main()
