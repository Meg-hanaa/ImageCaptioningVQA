"""
VQA Evaluation Script

Evaluates VQA models on test datasets with comprehensive metrics:
- Accuracy (exact match, relaxed match)
- F1 scores (token-level)
- Per-question-type analysis
- Confusion matrices
- Error analysis

Usage:
    # Evaluate on PathVQA test set
    python scripts/vqa_evaluation.py --model blip2 --checkpoint outputs/pathvqa_blip2/checkpoint_epoch_3.pt --dataset pathvqa --output eval_results.json
    
    # Evaluate on custom test file
    python scripts/vqa_evaluation.py --model blip2 --checkpoint outputs/pathvqa_blip2/checkpoint_epoch_3.pt --test_file custom_test.json --output results.json
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
from collections import defaultdict, Counter
import torch
from tqdm import tqdm
import pandas as pd
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from datasets import load_dataset
from scripts.vqa_inference import VQAInference


class VQAEvaluator:
    """VQA Model Evaluator with comprehensive metrics"""
    
    def __init__(self, inference_engine: VQAInference):
        """
        Initialize evaluator
        
        Args:
            inference_engine: VQAInference instance
        """
        self.inference = inference_engine
        self.results: List[Dict[str, Any]] = []
        self.metrics: Dict[str, Any] = {}
    
    @staticmethod
    def normalize_answer(answer: str) -> str:
        """Normalize answer for comparison"""
        import re
        answer = answer.lower().strip()
        # Remove punctuation
        answer = re.sub(r'[^\w\s]', '', answer)
        # Remove extra whitespace
        answer = ' '.join(answer.split())
        return answer
    
    def exact_match(self, pred: str, ground_truth: str) -> bool:
        """Check if prediction exactly matches ground truth (normalized)"""
        return self.normalize_answer(pred) == self.normalize_answer(ground_truth)
    
    def relaxed_match(self, pred: str, ground_truth: str) -> bool:
        """Check if prediction contains ground truth or vice versa"""
        pred_norm = self.normalize_answer(pred)
        gt_norm = self.normalize_answer(ground_truth)
        return gt_norm in pred_norm or pred_norm in gt_norm
    
    def token_f1(self, pred: str, ground_truth: str) -> float:
        """Calculate token-level F1 score"""
        pred_tokens = set(self.normalize_answer(pred).split())
        gt_tokens = set(self.normalize_answer(ground_truth).split())
        
        if not pred_tokens or not gt_tokens:
            return 0.0
        
        common_tokens = pred_tokens & gt_tokens
        
        if not common_tokens:
            return 0.0
        
        precision = len(common_tokens) / len(pred_tokens)
        recall = len(common_tokens) / len(gt_tokens)
        
        f1 = 2 * (precision * recall) / (precision + recall)
        return f1
    
    def evaluate_dataset(
        self,
        test_data: List[Dict[str, Any]],
        max_samples: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Evaluate model on test dataset
        
        Args:
            test_data: List of test examples with 'image_path', 'question', 'answer'
            max_samples: Maximum number of samples to evaluate (None for all)
            
        Returns:
            Dictionary with evaluation metrics
        """
        if max_samples:
            test_data = test_data[:max_samples]
        
        print(f"\nEvaluating on {len(test_data)} samples...")
        self.results = []
        
        # Run inference
        for item in tqdm(test_data, desc="Evaluating"):
            try:
                predicted = self.inference.answer_question(
                    item['image_path'],
                    item['question']
                )
                
                ground_truth = item['answer']
                
                # Calculate metrics for this sample
                exact = self.exact_match(predicted, ground_truth)
                relaxed = self.relaxed_match(predicted, ground_truth)
                f1 = self.token_f1(predicted, ground_truth)
                
                result = {
                    'image_path': item['image_path'],
                    'question': item['question'],
                    'predicted': predicted,
                    'ground_truth': ground_truth,
                    'exact_match': exact,
                    'relaxed_match': relaxed,
                    'token_f1': f1,
                    'question_type': item.get('question_type', 'unknown')
                }
                
                self.results.append(result)
            
            except Exception as e:
                print(f"\nError on sample: {e}")
                self.results.append({
                    'image_path': item.get('image_path', 'unknown'),
                    'question': item.get('question', 'unknown'),
                    'predicted': None,
                    'ground_truth': item.get('answer', 'unknown'),
                    'exact_match': False,
                    'relaxed_match': False,
                    'token_f1': 0.0,
                    'question_type': item.get('question_type', 'unknown'),
                    'error': str(e)
                })
        
        # Calculate aggregate metrics
        self.metrics = self._calculate_metrics()
        
        return self.metrics
    
    def _calculate_metrics(self) -> Dict[str, Any]:
        """Calculate aggregate metrics from results"""
        if not self.results:
            return {}
        
        # Filter out errors
        valid_results = [r for r in self.results if 'error' not in r]
        total = len(valid_results)
        
        if total == 0:
            return {'error': 'No valid results'}
        
        # Overall metrics
        exact_matches = sum(r['exact_match'] for r in valid_results)
        relaxed_matches = sum(r['relaxed_match'] for r in valid_results)
        avg_f1 = np.mean([r['token_f1'] for r in valid_results])
        
        metrics = {
            'total_samples': len(self.results),
            'valid_samples': total,
            'error_samples': len(self.results) - total,
            'exact_match_accuracy': exact_matches / total,
            'relaxed_match_accuracy': relaxed_matches / total,
            'average_token_f1': float(avg_f1),
        }
        
        # Per-question-type metrics
        question_types = defaultdict(list)
        for r in valid_results:
            question_types[r['question_type']].append(r)
        
        per_type_metrics = {}
        for qtype, type_results in question_types.items():
            if len(type_results) == 0:
                continue
            
            type_exact = sum(r['exact_match'] for r in type_results)
            type_f1 = np.mean([r['token_f1'] for r in type_results])
            
            per_type_metrics[qtype] = {
                'count': len(type_results),
                'exact_match_accuracy': type_exact / len(type_results),
                'average_token_f1': float(type_f1)
            }
        
        metrics['per_question_type'] = per_type_metrics
        
        # Answer length analysis
        pred_lengths = [len(r['predicted'].split()) for r in valid_results if r['predicted']]
        gt_lengths = [len(r['ground_truth'].split()) for r in valid_results]
        
        metrics['answer_length'] = {
            'predicted_avg': float(np.mean(pred_lengths)) if pred_lengths else 0,
            'predicted_std': float(np.std(pred_lengths)) if pred_lengths else 0,
            'ground_truth_avg': float(np.mean(gt_lengths)),
            'ground_truth_std': float(np.std(gt_lengths))
        }
        
        # Common errors
        incorrect = [r for r in valid_results if not r['exact_match']]
        if incorrect:
            # Most common incorrect predictions
            pred_counter = Counter(r['predicted'] for r in incorrect[:100])
            metrics['common_errors'] = {
                'top_incorrect_predictions': pred_counter.most_common(10)
            }
        
        return metrics
    
    def print_report(self):
        """Print evaluation report"""
        if not self.metrics:
            print("No metrics available. Run evaluate_dataset() first.")
            return
        
        print("\n" + "="*80)
        print("VQA EVALUATION REPORT")
        print("="*80)
        
        # Overall metrics
        print(f"\nTotal Samples: {self.metrics['total_samples']}")
        print(f"Valid Samples: {self.metrics['valid_samples']}")
        print(f"Error Samples: {self.metrics['error_samples']}")
        print(f"\nExact Match Accuracy: {self.metrics['exact_match_accuracy']:.4f} ({self.metrics['exact_match_accuracy']*100:.2f}%)")
        print(f"Relaxed Match Accuracy: {self.metrics['relaxed_match_accuracy']:.4f} ({self.metrics['relaxed_match_accuracy']*100:.2f}%)")
        print(f"Average Token F1: {self.metrics['average_token_f1']:.4f}")
        
        # Per-question-type metrics
        if 'per_question_type' in self.metrics and self.metrics['per_question_type']:
            print(f"\n{'─'*80}")
            print("PER-QUESTION-TYPE METRICS")
            print(f"{'─'*80}")
            
            for qtype, type_metrics in sorted(self.metrics['per_question_type'].items()):
                print(f"\n{qtype.upper()}:")
                print(f"  Count: {type_metrics['count']}")
                print(f"  Exact Match: {type_metrics['exact_match_accuracy']:.4f} ({type_metrics['exact_match_accuracy']*100:.2f}%)")
                print(f"  Avg F1: {type_metrics['average_token_f1']:.4f}")
        
        # Answer length analysis
        if 'answer_length' in self.metrics:
            print(f"\n{'─'*80}")
            print("ANSWER LENGTH ANALYSIS")
            print(f"{'─'*80}")
            print(f"Predicted: {self.metrics['answer_length']['predicted_avg']:.2f} ± {self.metrics['answer_length']['predicted_std']:.2f} tokens")
            print(f"Ground Truth: {self.metrics['answer_length']['ground_truth_avg']:.2f} ± {self.metrics['answer_length']['ground_truth_std']:.2f} tokens")
        
        # Sample errors
        print(f"\n{'─'*80}")
        print("SAMPLE PREDICTIONS")
        print(f"{'─'*80}")
        
        # Show correct and incorrect examples
        correct = [r for r in self.results if r.get('exact_match')]
        incorrect = [r for r in self.results if not r.get('exact_match') and 'error' not in r]
        
        if correct:
            print("\n✓ CORRECT EXAMPLES (first 3):")
            for i, r in enumerate(correct[:3], 1):
                print(f"\n{i}. Q: {r['question']}")
                print(f"   Pred: {r['predicted']}")
                print(f"   GT: {r['ground_truth']}")
        
        if incorrect:
            print("\n✗ INCORRECT EXAMPLES (first 3):")
            for i, r in enumerate(incorrect[:3], 1):
                print(f"\n{i}. Q: {r['question']}")
                print(f"   Pred: {r['predicted']}")
                print(f"   GT: {r['ground_truth']}")
                print(f"   F1: {r['token_f1']:.4f}")
        
        print("\n" + "="*80)
    
    def save_results(self, output_file: str):
        """Save detailed results and metrics to file"""
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        data = {
            'metrics': self.metrics,
            'results': self.results
        }
        
        if output_file.endswith('.json'):
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            print(f"\n✓ Results saved to: {output_file}")
        
        elif output_file.endswith('.csv'):
            # Save only results as CSV
            df = pd.DataFrame(self.results)
            df.to_csv(output_file, index=False)
            
            # Save metrics as separate JSON
            metrics_file = output_file.replace('.csv', '_metrics.json')
            with open(metrics_file, 'w') as f:
                json.dump(self.metrics, f, indent=2)
            
            print(f"\n✓ Results saved to: {output_file}")
            print(f"✓ Metrics saved to: {metrics_file}")


def load_test_data(dataset_name: str, data_dir: str, test_file: Optional[str] = None) -> List[Dict[str, Any]]:
    """Load test data from dataset or file"""
    
    if test_file:
        # Load from custom file
        print(f"Loading test data from: {test_file}")
        with open(test_file, 'r') as f:
            data = json.load(f)
        return data
    
    # Load from HuggingFace dataset
    print(f"Loading {dataset_name} test set from HuggingFace...")
    
    if dataset_name == 'pathvqa':
        dataset = load_dataset('flaviagiammarino/path-vqa', split='test')
    elif dataset_name == 'vqa_v2':
        dataset = load_dataset('HuggingFaceM4/VQAv2', split='validation')
    elif dataset_name == 'okvqa':
        dataset = load_dataset('Multimodal-Fatima/OK-VQA', split='test')
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    
    # Convert to list format
    test_data = []
    for item in dataset:
        # Note: HuggingFace datasets have PIL images embedded
        # For evaluation, we need to save them temporarily or handle differently
        item_dict: Any = item  # Cast to Any for HuggingFace dataset typing
        test_data.append({
            'image': item_dict['image'],  # PIL Image object
            'image_path': None,  # Will handle in-memory
            'question': item_dict['question'],
            'answer': item_dict['answer'],
            'question_type': item_dict.get('question_type', 'unknown')
        })
    
    return test_data


def main():
    parser = argparse.ArgumentParser(description="VQA Evaluation Script")
    
    # Model configuration
    parser.add_argument('--model', type=str, default='blip2',
                        choices=['blip2', 'llava'],
                        help='Model type')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to trained checkpoint')
    parser.add_argument('--base_model', type=str, default='Salesforce/blip2-opt-2.7b',
                        help='Base model from HuggingFace')
    
    # Dataset configuration
    parser.add_argument('--dataset', type=str, default=None,
                        choices=['pathvqa', 'vqa_v2', 'okvqa', 'vqa_rad'],
                        help='Dataset name (auto-loads test split)')
    parser.add_argument('--data_dir', type=str, default='data',
                        help='Data directory for local datasets')
    parser.add_argument('--test_file', type=str, default=None,
                        help='Custom test file (JSON format)')
    
    # Evaluation parameters
    parser.add_argument('--max_samples', type=int, default=None,
                        help='Maximum samples to evaluate (None for all)')
    parser.add_argument('--output', type=str, default='evaluation_results.json',
                        help='Output file for results')
    
    args = parser.parse_args()
    
    # Initialize inference engine
    print("Initializing VQA inference engine...")
    inference = VQAInference(
        model_name=args.model,
        checkpoint_path=args.checkpoint,
        base_model=args.base_model
    )
    
    # Initialize evaluator
    evaluator = VQAEvaluator(inference)
    
    # Load test data
    if not args.dataset and not args.test_file:
        print("Error: Must provide either --dataset or --test_file")
        return
    
    test_data = load_test_data(args.dataset, args.data_dir, args.test_file)
    print(f"Loaded {len(test_data)} test samples")
    
    # Handle HuggingFace datasets with embedded images
    # Save images temporarily for evaluation
    if test_data and test_data[0].get('image') and not test_data[0].get('image_path'):
        print("Converting embedded images to temporary files...")
        import tempfile
        temp_dir = tempfile.mkdtemp()
        
        for i, item in enumerate(test_data):
            temp_path = os.path.join(temp_dir, f"temp_image_{i}.jpg")
            item['image'].save(temp_path)
            item['image_path'] = temp_path
    
    # Run evaluation
    metrics = evaluator.evaluate_dataset(test_data, max_samples=args.max_samples)
    
    # Print report
    evaluator.print_report()
    
    # Save results
    evaluator.save_results(args.output)
    
    print(f"\n✓ Evaluation complete!")


if __name__ == "__main__":
    main()
