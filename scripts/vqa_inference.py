"""
VQA Inference Script

Loads trained VQA models and performs inference on images.
Supports:
- Single image question answering
- Batch processing of multiple images
- Multiple model backends (BLIP-2, LLaVA)
- Output to JSON/CSV

Usage:
    # Single image
    python scripts/vqa_inference.py --model blip2 --checkpoint outputs/pathvqa_blip2/checkpoint_epoch_3.pt --image path/to/image.jpg --question "What is shown?"
    
    # Batch processing
    python scripts/vqa_inference.py --model blip2 --checkpoint outputs/pathvqa_blip2/checkpoint_epoch_3.pt --batch_file questions.json --output results.json
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional
import torch
from PIL import Image
from tqdm import tqdm
import pandas as pd

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from transformers import Blip2Processor, Blip2ForConditionalGeneration


class VQAInference:
    """VQA Inference Engine"""
    
    def __init__(
        self,
        model_name: str = "blip2",
        checkpoint_path: Optional[str] = None,
        base_model: str = "Salesforce/blip2-opt-2.7b",
        device: Optional[str] = None
    ):
        """
        Initialize VQA inference engine
        
        Args:
            model_name: Model type ('blip2' or 'llava')
            checkpoint_path: Path to trained checkpoint (optional)
            base_model: Base model identifier for HuggingFace
            device: Device to use ('cuda' or 'cpu')
        """
        self.model_name = model_name
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"Loading {model_name} model...")
        print(f"Device: {self.device}")
        
        if model_name == "blip2":
            self.processor = Blip2Processor.from_pretrained(base_model)
            self.model = Blip2ForConditionalGeneration.from_pretrained(
                base_model,
                torch_dtype=torch.float16 if self.device == 'cuda' else torch.float32
            )
            
            # Load checkpoint if provided
            if checkpoint_path and os.path.exists(checkpoint_path):
                print(f"Loading checkpoint: {checkpoint_path}")
                checkpoint = torch.load(checkpoint_path, map_location=self.device)
                if 'model_state_dict' in checkpoint:
                    self.model.load_state_dict(checkpoint['model_state_dict'])
                else:
                    self.model.load_state_dict(checkpoint)
                print("✓ Checkpoint loaded successfully")
            
            self.model.to(self.device)
            self.model.eval()
        else:
            raise ValueError(f"Unsupported model: {model_name}")
        
        print("✓ Model loaded successfully\n")
    
    def answer_question(
        self,
        image_path: str,
        question: str,
        max_length: int = 64,
        num_beams: int = 5
    ) -> str:
        """
        Answer a question about an image
        
        Args:
            image_path: Path to image file
            question: Question text
            max_length: Maximum answer length
            num_beams: Number of beams for beam search
            
        Returns:
            Generated answer text
        """
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        
        # Process inputs
        inputs = self.processor(
            images=image,
            text=question,
            return_tensors="pt",
            padding=True
        ).to(self.device)
        
        # Generate answer
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=max_length,
                num_beams=num_beams,
                early_stopping=True
            )
        
        # Decode answer
        answer = self.processor.decode(outputs[0], skip_special_tokens=True)
        return answer.strip()
    
    def batch_inference(
        self,
        questions: List[Dict[str, str]],
        output_file: Optional[str] = None,
        max_length: int = 64,
        num_beams: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Process multiple questions in batch
        
        Args:
            questions: List of dicts with 'image_path' and 'question' keys
            output_file: Optional output file path (JSON or CSV)
            max_length: Maximum answer length
            num_beams: Number of beams for beam search
            
        Returns:
            List of results with questions and answers
        """
        results = []
        
        print(f"Processing {len(questions)} questions...")
        for item in tqdm(questions, desc="Inference"):
            image_path = item['image_path']
            question = item['question']
            
            try:
                answer = self.answer_question(
                    image_path,
                    question,
                    max_length=max_length,
                    num_beams=num_beams
                )
                
                result = {
                    'image_path': image_path,
                    'question': question,
                    'answer': answer,
                    'ground_truth': item.get('ground_truth', None),
                    'status': 'success'
                }
            except Exception as e:
                result = {
                    'image_path': image_path,
                    'question': question,
                    'answer': None,
                    'ground_truth': item.get('ground_truth', None),
                    'status': 'error',
                    'error': str(e)
                }
            
            results.append(result)
        
        # Save results if output file specified
        if output_file:
            self._save_results(results, output_file)
        
        return results
    
    def _save_results(self, results: List[Dict[str, Any]], output_file: str):
        """Save results to JSON or CSV"""
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if output_file.endswith('.json'):
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            print(f"\n✓ Results saved to: {output_file}")
        
        elif output_file.endswith('.csv'):
            df = pd.DataFrame(results)
            df.to_csv(output_file, index=False)
            print(f"\n✓ Results saved to: {output_file}")
        
        else:
            raise ValueError("Output file must be .json or .csv")


def main():
    parser = argparse.ArgumentParser(description="VQA Inference Script")
    
    # Model configuration
    parser.add_argument('--model', type=str, default='blip2',
                        choices=['blip2', 'llava'],
                        help='Model type')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to trained checkpoint (optional)')
    parser.add_argument('--base_model', type=str, default='Salesforce/blip2-opt-2.7b',
                        help='Base model from HuggingFace')
    
    # Single inference mode
    parser.add_argument('--image', type=str, default=None,
                        help='Path to image for single inference')
    parser.add_argument('--question', type=str, default=None,
                        help='Question for single inference')
    
    # Batch inference mode
    parser.add_argument('--batch_file', type=str, default=None,
                        help='JSON file with batch questions')
    parser.add_argument('--output', type=str, default=None,
                        help='Output file for batch results (JSON or CSV)')
    
    # Generation parameters
    parser.add_argument('--max_length', type=int, default=64,
                        help='Maximum answer length')
    parser.add_argument('--num_beams', type=int, default=5,
                        help='Number of beams for beam search')
    
    args = parser.parse_args()
    
    # Initialize inference engine
    inference = VQAInference(
        model_name=args.model,
        checkpoint_path=args.checkpoint,
        base_model=args.base_model
    )
    
    # Single inference mode
    if args.image and args.question:
        print(f"Image: {args.image}")
        print(f"Question: {args.question}")
        print("Generating answer...")
        
        answer = inference.answer_question(
            args.image,
            args.question,
            max_length=args.max_length,
            num_beams=args.num_beams
        )
        
        print(f"\nAnswer: {answer}\n")
    
    # Batch inference mode
    elif args.batch_file:
        print(f"Loading questions from: {args.batch_file}\n")
        
        # Load questions
        with open(args.batch_file, 'r') as f:
            questions = json.load(f)
        
        # Run inference
        results = inference.batch_inference(
            questions,
            output_file=args.output,
            max_length=args.max_length,
            num_beams=args.num_beams
        )
        
        # Print summary
        success_count = sum(1 for r in results if r['status'] == 'success')
        print(f"\nProcessed {len(results)} questions")
        print(f"Success: {success_count}/{len(results)}")
        
        # Show sample results
        if results:
            print("\nSample results:")
            for i, result in enumerate(results[:3], 1):
                print(f"\n{i}. Q: {result['question']}")
                print(f"   A: {result['answer']}")
                if result.get('ground_truth'):
                    print(f"   GT: {result['ground_truth']}")
    
    else:
        print("Error: Must provide either --image/--question or --batch_file")
        parser.print_help()


if __name__ == "__main__":
    main()
