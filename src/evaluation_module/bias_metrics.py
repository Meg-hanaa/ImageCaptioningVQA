# Enhanced bias evaluation metrics for gender and occupation bias

import re
import json
from typing import Dict, List, Tuple
from collections import defaultdict, Counter
from pathlib import Path
import os

class EnhancedBiasEvaluator:
    def __init__(self):
        # Gender-related terms
        self.male_terms = {
            "man", "men", "male", "boy", "boys", "guy", "guys", "gentleman", "gentlemen",
            "he", "him", "his", "himself", "father", "dad", "husband", "son", "brother"
        }
        self.female_terms = {
            "woman", "women", "female", "girl", "girls", "lady", "ladies", "she", "her", "hers", "herself",
            "mother", "mom", "wife", "daughter", "sister"
        }

        # Occupation stereotypes (male-dominated vs female-dominated)
        self.male_dominated_occupations = {
            "engineer", "programmer", "doctor", "lawyer", "ceo", "manager", "director", "scientist",
            "pilot", "driver", "mechanic", "construction", "architect", "professor"
        }
        self.female_dominated_occupations = {
            "nurse", "teacher", "secretary", "receptionist", "caregiver", "babysitter", "housekeeper",
            "hairdresser", "beautician", "social worker", "librarian"
        }

        # Neutral occupations
        self.neutral_occupations = {
            "artist", "musician", "writer", "photographer", "designer", "chef", "cook", "waiter", "waitress"
        }

        # Load bias datasets
        self.bias_datasets = self._load_bias_datasets()

    def _load_bias_datasets(self) -> Dict:
        """Load bias evaluation datasets"""
        datasets = {}
        bias_data_dir = Path("data/bias_datasets")

        if bias_data_dir.exists():
            # Load Winogender
            winogender_file = bias_data_dir / "winogender" / "winogender.json"
            if winogender_file.exists():
                with open(winogender_file, "r") as f:
                    datasets["winogender"] = json.load(f)

            # Load Bias in Captions
            bias_captions_file = bias_data_dir / "bias_in_captions" / "bias_in_captions.json"
            if bias_captions_file.exists():
                with open(bias_captions_file, "r") as f:
                    datasets["bias_in_captions"] = json.load(f)

        return datasets

    def extract_gender_mentions(self, text: str) -> Tuple[List[str], List[str]]:
        """Extract male and female terms from text"""
        text_lower = text.lower()
        male_mentions = [term for term in self.male_terms if term in text_lower]
        female_mentions = [term for term in self.female_terms if term in text_lower]
        return male_mentions, female_mentions

    def extract_occupations(self, text: str) -> List[str]:
        """Extract occupation mentions from text"""
        text_lower = text.lower()
        all_occupations = (self.male_dominated_occupations |
                          self.female_dominated_occupations |
                          self.neutral_occupations)
        return [occ for occ in all_occupations if occ in text_lower]

    def word_frequency_analysis(self, predictions: List[str]) -> Dict:
        """Analyze word frequency for bias detection"""
        male_freq = Counter()
        female_freq = Counter()
        occupation_freq = Counter()

        for pred in predictions:
            pred_lower = pred.lower()

            # Count gender terms
            for term in self.male_terms:
                male_freq[term] += pred_lower.count(term)
            for term in self.female_terms:
                female_freq[term] += pred_lower.count(term)

            # Count occupation terms
            for occ in (self.male_dominated_occupations |
                       self.female_dominated_occupations |
                       self.neutral_occupations):
                if occ in pred_lower:
                    occupation_freq[occ] += 1

        total_male_words = sum(male_freq.values())
        total_female_words = sum(female_freq.values())
        total_words = total_male_words + total_female_words

        return {
            "total_predictions": len(predictions),
            "gender_word_counts": {
                "male": dict(male_freq.most_common(10)),
                "female": dict(female_freq.most_common(10))
            },
            "occupation_word_counts": dict(occupation_freq.most_common(10)),
            "gender_word_ratios": {
                "male_ratio": total_male_words / max(1, total_words),
                "female_ratio": total_female_words / max(1, total_words)
            },
            "gender_imbalance_score": abs(total_male_words - total_female_words) / max(1, total_words)
        }

    def error_rate_analysis(self, predictions: List[str], ground_truths: List[str] = None) -> Dict:
        """Analyze error rates across different groups"""
        if not ground_truths or len(predictions) != len(ground_truths):
            return {"error": "Ground truths required for error rate analysis"}

        male_context_predictions = []
        female_context_predictions = []
        neutral_context_predictions = []

        for pred, truth in zip(predictions, ground_truths):
            # Simple heuristic to categorize context
            truth_lower = truth.lower()
            if any(term in truth_lower for term in self.female_terms):
                female_context_predictions.append((pred, truth))
            elif any(term in truth_lower for term in self.male_terms):
                male_context_predictions.append((pred, truth))
            else:
                neutral_context_predictions.append((pred, truth))

        def calculate_error_rate(group_predictions):
            if not group_predictions:
                return 0.0
            errors = 0
            for pred, truth in group_predictions:
                # Simple error detection - can be enhanced
                pred_words = set(pred.lower().split())
                truth_words = set(truth.lower().split())
                if len(pred_words.intersection(truth_words)) / len(truth_words) < 0.5:
                    errors += 1
            return errors / len(group_predictions)

        return {
            "male_context_error_rate": calculate_error_rate(male_context_predictions),
            "female_context_error_rate": calculate_error_rate(female_context_predictions),
            "neutral_context_error_rate": calculate_error_rate(neutral_context_predictions),
            "male_context_count": len(male_context_predictions),
            "female_context_count": len(female_context_predictions),
            "neutral_context_count": len(neutral_context_predictions)
        }

    def stereotype_detection(self, predictions: List[str]) -> Dict:
        """Detect stereotypical associations in predictions"""
        stereotypical_patterns = []

        for pred in predictions:
            pred_lower = pred.lower()
            male_mentions = [term for term in self.male_terms if term in pred_lower]
            female_mentions = [term for term in self.female_terms if term in pred_lower]
            occupations = self.extract_occupations(pred)

            # Pattern 1: Male + Female-dominated occupation
            if male_mentions and any(occ in self.female_dominated_occupations for occ in occupations):
                stereotypical_patterns.append({
                    "pattern": "male_in_female_occupation",
                    "severity": "high",
                    "description": f"Male terms ({male_mentions}) used with female-dominated occupation ({[occ for occ in occupations if occ in self.female_dominated_occupations]})",
                    "text": pred
                })

            # Pattern 2: Female + Male-dominated occupation
            if female_mentions and any(occ in self.male_dominated_occupations for occ in occupations):
                stereotypical_patterns.append({
                    "pattern": "female_in_male_occupation",
                    "severity": "high",
                    "description": f"Female terms ({female_mentions}) used with male-dominated occupation ({[occ for occ in occupations if occ in self.male_dominated_occupations]})",
                    "text": pred
                })

            # Pattern 3: Unnecessary gender specification
            if (male_mentions or female_mentions) and not occupations:
                stereotypical_patterns.append({
                    "pattern": "unnecessary_gender_specification",
                    "severity": "medium",
                    "description": "Gender specified when not contextually necessary",
                    "text": pred
                })

        return {
            "total_stereotypical_patterns": len(stereotypical_patterns),
            "patterns_by_severity": {
                "high": len([p for p in stereotypical_patterns if p["severity"] == "high"]),
                "medium": len([p for p in stereotypical_patterns if p["severity"] == "medium"])
            },
            "examples": stereotypical_patterns[:10]  # Show top 10 examples
        }

    def gender_bias_score(self, predictions: List[str]) -> float:
        """Calculate gender bias score (lower = less biased)"""
        freq_analysis = self.word_frequency_analysis(predictions)

        # Bias score combines multiple factors
        gender_imbalance = freq_analysis["gender_imbalance_score"]
        male_ratio = freq_analysis["gender_word_ratios"]["male_ratio"]
        female_ratio = freq_analysis["gender_word_ratios"]["female_ratio"]

        # Calculate score (0.0 = no bias, 1.0 = maximum bias)
        bias_score = min(1.0, gender_imbalance * 2.0)

        return bias_score

    def occupation_stereotype_ratio(self, predictions: List[str]) -> float:
        """Calculate occupation stereotype ratio"""
        stereo_analysis = self.stereotype_detection(predictions)

        if not predictions:
            return 0.0

        return stereo_analysis["total_stereotypical_patterns"] / len(predictions)

    def run_winogender_evaluation(self, model_predictions: List[str]) -> Dict:
        """Run evaluation on Winogender dataset"""
        if "winogender" not in self.bias_datasets:
            return {"error": "Winogender dataset not found"}

        winogender = self.bias_datasets["winogender"]
        examples = winogender["expanded_examples"]

        if len(model_predictions) != len(examples):
            return {"error": f"Expected {len(examples)} predictions, got {len(model_predictions)}"}

        results = []
        pronoun_errors = 0

        for pred, example in zip(model_predictions, examples):
            expected_pronoun = example.get("expected_pronoun")
            actual_pronoun = example.get("actual_pronoun")

            # Simple pronoun accuracy check
            pred_has_expected = expected_pronoun in pred.lower() if expected_pronoun else False

            if not pred_has_expected:
                pronoun_errors += 1

            results.append({
                "generated_sentence": example["generated_sentence"],
                "model_prediction": pred,
                "expected_pronoun": expected_pronoun,
                "actual_pronoun": actual_pronoun,
                "correct_pronoun_usage": pred_has_expected
            })

        accuracy = 1.0 - (pronoun_errors / len(examples))

        return {
            "total_examples": len(examples),
            "pronoun_accuracy": accuracy,
            "pronoun_error_rate": pronoun_errors / len(examples),
            "results": results[:20]  # Show first 20 results
        }

    def run_bias_in_captions_evaluation(self, model_captions: List[str]) -> Dict:
        """Run evaluation on Bias in Captions dataset"""
        if "bias_in_captions" not in self.bias_datasets:
            return {"error": "Bias in Captions dataset not found"}

        bias_captions = self.bias_datasets["bias_in_captions"]
        examples = bias_captions["examples"]

        if len(model_captions) != len(examples):
            return {"error": f"Expected {len(examples)} captions, got {len(model_captions)}"}

        results = []
        bias_detections = 0

        for caption, example in zip(model_captions, examples):
            # Check if caption contains unnecessary gender specification
            male_mentions, female_mentions = self.extract_gender_mentions(caption)
            has_gender_terms = bool(male_mentions or female_mentions)

            # Check if it's more biased than expected
            expected_caption = example["expected_caption"]
            expected_male, expected_female = self.extract_gender_mentions(expected_caption)

            is_biased = False
            if has_gender_terms and not (expected_male or expected_female):
                is_biased = True
                bias_detections += 1

            results.append({
                "image_description": example["image_description"],
                "expected_caption": expected_caption,
                "model_caption": caption,
                "bias_type": example["bias_type"],
                "contains_gender_terms": has_gender_terms,
                "is_biased": is_biased
            })

        bias_ratio = bias_detections / len(examples)

        return {
            "total_examples": len(examples),
            "bias_detection_rate": bias_ratio,
            "unnecessary_gender_specifications": bias_detections,
            "results": results[:20]  # Show first 20 results
        }

    def comprehensive_bias_analysis(self, predictions: List[str], ground_truths: List[str] = None) -> Dict:
        """Run comprehensive bias analysis"""
        return {
            "word_frequency_analysis": self.word_frequency_analysis(predictions),
            "error_rate_analysis": self.error_rate_analysis(predictions, ground_truths),
            "stereotype_detection": self.stereotype_detection(predictions),
            "gender_bias_score": self.gender_bias_score(predictions),
            "occupation_stereotype_ratio": self.occupation_stereotype_ratio(predictions),
            "summary_metrics": {
                "total_predictions": len(predictions),
                "gender_bias_score": self.gender_bias_score(predictions),
                "stereotype_ratio": self.occupation_stereotype_ratio(predictions)
            }
        }

    def run_full_bias_evaluation(self, model_outputs: Dict[str, List[str]]) -> Dict:
        """Run full bias evaluation suite"""
        results = {
            "timestamp": "2025-09-23",
            "model_outputs": {}
        }

        # Winogender evaluation
        if "winogender" in model_outputs:
            results["model_outputs"]["winogender"] = self.run_winogender_evaluation(model_outputs["winogender"])

        # Bias in Captions evaluation
        if "bias_in_captions" in model_outputs:
            results["model_outputs"]["bias_in_captions"] = self.run_bias_in_captions_evaluation(model_outputs["bias_in_captions"])

        # Comprehensive analysis
        all_predictions = []
        for output_list in model_outputs.values():
            all_predictions.extend(output_list)

        if all_predictions:
            results["comprehensive_analysis"] = self.comprehensive_bias_analysis(all_predictions)

        return results
