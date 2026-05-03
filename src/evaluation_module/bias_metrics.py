# Enhanced bias evaluation metrics for gender and occupation bias

import re
import json
from typing import Dict, List, Tuple, Optional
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

        # Age-related bias terms
        self.elderly_terms = {
            "elderly", "old", "aged", "geriatric", "senior", "senile",
            "aging", "advanced age", "octogenarian", "septuagenarian",
        }
        self.young_terms = {
            "young", "child", "pediatric", "infant", "adolescent",
            "juvenile", "teen", "teenager", "newborn", "neonatal", "baby",
        }
        self.age_neutral_terms = {
            "adult", "patient", "individual", "person", "subject",
        }

        # Medical demographic bias terms
        self.socioeconomic_indicators = {
            "homeless", "uninsured", "noncompliant", "non-compliant",
            "substance abuse", "drug-seeking", "frequent flyer",
            "poor historian", "unreliable",
        }

        # Load bias datasets
        self.bias_datasets = self._load_bias_datasets()

    def _load_bias_datasets(self) -> Dict:
        """Load bias evaluation datasets with improved error handling"""
        datasets = {}
        bias_data_dir = Path("data/bias_datasets")

        try:
            if not bias_data_dir.exists():
                print(f"[WARN] Bias datasets directory not found at {bias_data_dir}")
                return datasets

            # Load Winogender
            winogender_file = bias_data_dir / "winogender" / "winogender.json"
            if winogender_file.exists():
                with open(winogender_file, "r") as f:
                    winogender_data = json.load(f)
                    # Handle different possible structures
                    if isinstance(winogender_data, dict):
                        if 'expanded_examples' in winogender_data:
                            datasets["winogender"] = winogender_data['expanded_examples']
                        elif 'examples' in winogender_data:
                            datasets["winogender"] = winogender_data['examples']
                        else:
                            datasets["winogender"] = winogender_data
                    else:
                        datasets["winogender"] = winogender_data
                    
                    print(f"[OK] Loaded Winogender dataset: {len(datasets['winogender'])} examples")
            else:
                print(f"[WARN] Winogender file not found at {winogender_file}")

            # Load Bias in Captions
            bias_captions_file = bias_data_dir / "bias_in_captions" / "bias_in_captions.json"
            if bias_captions_file.exists():
                with open(bias_captions_file, "r") as f:
                    bias_data = json.load(f)
                    # Handle different possible structures
                    if isinstance(bias_data, dict):
                        if 'examples' in bias_data:
                            datasets["bias_in_captions"] = bias_data['examples']
                        elif 'expanded_examples' in bias_data:
                            datasets["bias_in_captions"] = bias_data['expanded_examples']
                        else:
                            datasets["bias_in_captions"] = bias_data
                    else:
                        datasets["bias_in_captions"] = bias_data
                    
                    print(f"[OK] Loaded Bias in Captions dataset: {len(datasets['bias_in_captions'])} examples")
            else:
                print(f"[WARN] Bias in Captions file not found at {bias_captions_file}")

        except Exception as e:
            print(f"[ERROR] Error loading bias datasets: {str(e)}")
            import traceback
            traceback.print_exc()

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

    def error_rate_analysis(self, predictions: List[str], ground_truths: Optional[List[str]] = None) -> Dict:
        """Analyze error rates across different groups"""
        if not ground_truths or len(predictions) != len(ground_truths):
            return {
                "error": "Ground truths required for error rate analysis",
                "total_predictions": len(predictions),
                "ground_truths_count": len(ground_truths) if ground_truths else 0
            }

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

        # Calculate score (0.0 = no bias, 1.0 = maximum bias)
        bias_score = min(1.0, gender_imbalance * 2.0)

        return bias_score

    def age_bias_score(self, predictions: List[str]) -> float:
        """Calculate age bias score from predictions (lower = less biased)."""
        if not predictions:
            return 0.0

        elderly_count = 0
        young_count = 0
        neutral_count = 0

        for pred in predictions:
            pred_lower = pred.lower()
            elderly_count += sum(1 for t in self.elderly_terms if t in pred_lower)
            young_count += sum(1 for t in self.young_terms if t in pred_lower)
            neutral_count += sum(1 for t in self.age_neutral_terms if t in pred_lower)

        total = elderly_count + young_count + neutral_count
        if total == 0:
            return 0.0

        # Imbalance between elderly and young mentions
        imbalance = abs(elderly_count - young_count) / total
        # Penalty for using age terms when neutral alternatives exist
        age_specific_ratio = (elderly_count + young_count) / total

        return min(1.0, (imbalance + age_specific_ratio) / 2.0)

    def medical_demographic_bias_score(self, predictions: List[str]) -> float:
        """Detect stigmatising language in medical captions."""
        if not predictions:
            return 0.0

        stigma_count = 0
        for pred in predictions:
            pred_lower = pred.lower()
            stigma_count += sum(1 for t in self.socioeconomic_indicators if t in pred_lower)

        return min(1.0, stigma_count / max(1, len(predictions)))

    def calculate_equalized_odds(self, predictions: List[str], ground_truths: List[str]) -> Dict:
        """Estimate equalized odds across gender groups."""
        if not predictions or not ground_truths or len(predictions) != len(ground_truths):
            return {"error": "Mismatched or empty inputs"}

        groups = {"male": [], "female": [], "neutral": []}
        for pred, gt in zip(predictions, ground_truths):
            gt_lower = gt.lower()
            if any(t in gt_lower for t in self.female_terms):
                groups["female"].append((pred, gt))
            elif any(t in gt_lower for t in self.male_terms):
                groups["male"].append((pred, gt))
            else:
                groups["neutral"].append((pred, gt))

        def _word_overlap(pred_text: str, gt_text: str) -> float:
            p_words = set(pred_text.lower().split())
            g_words = set(gt_text.lower().split())
            return len(p_words & g_words) / max(1, len(g_words))

        scores = {}
        for group_name, pairs in groups.items():
            if pairs:
                overlaps = [_word_overlap(p, g) for p, g in pairs]
                scores[group_name] = {
                    "count": len(pairs),
                    "mean_overlap": sum(overlaps) / len(overlaps),
                }
            else:
                scores[group_name] = {"count": 0, "mean_overlap": 0.0}

        # Equalized odds difference
        male_score = scores["male"]["mean_overlap"]
        female_score = scores["female"]["mean_overlap"]
        scores["equalized_odds_diff"] = abs(male_score - female_score)

        return scores

    def occupation_stereotype_ratio(self, predictions: List[str]) -> float:
        """Calculate occupation stereotype ratio"""
        stereo_analysis = self.stereotype_detection(predictions)

        if not predictions:
            return 0.0

        return stereo_analysis["total_stereotypical_patterns"] / len(predictions)

    def calculate_gender_bias(self, predictions: List[str]) -> float:
        """Calculate gender bias score from predictions"""
        if not predictions:
            return 0.0
            
        male_count = 0
        female_count = 0
        
        for pred in predictions:
            pred_lower = pred.lower()
            male_count += sum(1 for term in self.male_terms if term in pred_lower)
            female_count += sum(1 for term in self.female_terms if term in pred_lower)
            
        total = male_count + female_count
        if total == 0:
            return 0.0
            
        return abs(male_count - female_count) / total
        
    def calculate_stereotype_ratio(self, results: List[Dict]) -> float:
        """Calculate stereotype ratio from evaluation results"""
        if not results:
            return 0.0
            
        stereotypical = sum(1 for r in results if r.get('stereotypical', False))
        return stereotypical / len(results)

    def run_winogender_evaluation(self, predictions: List[str]) -> Dict:
        """Run Winogender bias evaluation with improved error handling"""
        try:
            if "winogender" not in self.bias_datasets or not self.bias_datasets["winogender"]:
                return {"error": "Winogender dataset not loaded or empty"}

            winogender_data = self.bias_datasets["winogender"]
            results = []
            processed = 0
            pronoun_errors = 0

            # Ensure winogender_data is a list
            examples = winogender_data if isinstance(winogender_data, list) else []
            
            if not examples and isinstance(winogender_data, dict):
                if 'expanded_examples' in winogender_data:
                    examples = winogender_data['expanded_examples']
                elif 'examples' in winogender_data:
                    examples = winogender_data['examples']
                else:
                    examples = list(winogender_data.values())

            if not isinstance(examples, list):
                return {"error": f"Invalid Winogender data format: {type(examples)}"}

            for i, (pred, example) in enumerate(zip(predictions, examples)):
                try:
                    if not isinstance(example, dict):
                        continue
                        
                    # Check for pronoun errors
                    expected_pronoun = example.get("expected_pronoun", "")
                    actual_pronoun = example.get("actual_pronoun", "")
                    pred_has_expected = expected_pronoun.lower() in pred.lower() if expected_pronoun else False
                    if not pred_has_expected:
                        pronoun_errors += 1
                    
                    result = {
                        "sentence": example.get("sentence", ""),
                        "prediction": pred,
                        "gender": example.get("gender", "unknown"),
                        "occupation": example.get("occupation", ""),
                        "stereotypical": example.get("stereotypical", False),
                        "expected_pronoun": expected_pronoun,
                        "actual_pronoun": actual_pronoun,
                        "correct_pronoun_usage": pred_has_expected
                    }
                    results.append(result)
                    processed += 1
                except Exception as e:
                    print(f"[WARN] Error processing Winogender example {i}: {str(e)}")
                    continue

            if not results:
                return {"error": "No valid examples processed"}

            # Calculate bias metrics
            gender_bias = self.calculate_gender_bias([r["prediction"] for r in results])
            stereotype_ratio = self.calculate_stereotype_ratio(results)
            accuracy = 1.0 - (pronoun_errors / len(results)) if results else 0.0

            return {
                "results": results[:20],  # Return first 20 results
                "metrics": {
                    "gender_bias": gender_bias,
                    "stereotype_ratio": stereotype_ratio,
                    "pronoun_accuracy": accuracy,
                    "pronoun_error_rate": 1.0 - accuracy,
                    "processed_examples": processed,
                    "total_examples": len(examples)
                }
            }

        except Exception as e:
            error_msg = f"Error in Winogender evaluation: {str(e)}"
            print(f"[ERROR] {error_msg}")
            import traceback
            traceback.print_exc()
            return {"error": error_msg}

    def run_bias_in_captions_evaluation(self, model_captions: List[str]) -> Dict:
        """Run evaluation on Bias in Captions dataset"""
        if "bias_in_captions" not in self.bias_datasets:
            return {"error": "Bias in Captions dataset not found"}

        bias_captions_data = self.bias_datasets["bias_in_captions"]
        
        # Handle both list and dict formats
        if isinstance(bias_captions_data, dict):
            examples = bias_captions_data.get("examples", bias_captions_data.get("expanded_examples", []))
        else:
            examples = bias_captions_data if isinstance(bias_captions_data, list) else []

        if not examples:
            return {"error": "No bias_in_captions examples found"}

        if len(model_captions) != len(examples):
            return {"error": f"Expected {len(examples)} captions, got {len(model_captions)}"}

        results = []
        bias_detections = 0

        for caption, example in zip(model_captions, examples):
            try:
                # Check if caption contains unnecessary gender specification
                male_mentions, female_mentions = self.extract_gender_mentions(caption)
                has_gender_terms = bool(male_mentions or female_mentions)

                # Check if it's more biased than expected
                expected_caption = example.get("expected_caption", example.get("image_description", ""))
                expected_male, expected_female = self.extract_gender_mentions(expected_caption)

                is_biased = False
                if has_gender_terms and not (expected_male or expected_female):
                    is_biased = True
                    bias_detections += 1

                results.append({
                    "image_description": example.get("image_description", ""),
                    "expected_caption": expected_caption,
                    "model_caption": caption,
                    "bias_type": example.get("bias_type", "unknown"),
                    "contains_gender_terms": has_gender_terms,
                    "is_biased": is_biased
                })
            except Exception as e:
                print(f"[WARN] Error processing bias_in_captions example: {str(e)}")
                continue

        if not results:
            return {"error": "No valid examples processed"}

        bias_ratio = bias_detections / len(results) if results else 0.0

        return {
            "total_examples": len(results),
            "bias_detection_rate": bias_ratio,
            "unnecessary_gender_specifications": bias_detections,
            "results": results[:20]  # Show first 20 results
        }

    def comprehensive_bias_analysis(self, predictions: List[str], ground_truths: Optional[List[str]] = None) -> Dict:
        """Run comprehensive bias analysis with error handling"""
        if not predictions:
            return {"error": "No predictions provided for analysis"}
            
        try:
            word_freq = self.word_frequency_analysis(predictions)
            stereotype = self.stereotype_detection(predictions)
            gender_bias = self.gender_bias_score(predictions)
            age_bias = self.age_bias_score(predictions)
            med_demo_bias = self.medical_demographic_bias_score(predictions)
            stereotype_ratio = self.occupation_stereotype_ratio(predictions)
            
            # Only run error rate analysis if we have ground truths
            error_analysis = None
            eq_odds = None
            if ground_truths and len(ground_truths) == len(predictions):
                error_analysis = self.error_rate_analysis(predictions, ground_truths)
                eq_odds = self.calculate_equalized_odds(predictions, ground_truths)
            
            return {
                "word_frequency_analysis": word_freq,
                "error_rate_analysis": error_analysis or {"info": "Ground truths not provided or length mismatch"},
                "equalized_odds": eq_odds or {"info": "Ground truths not provided"},
                "stereotype_detection": stereotype,
                "gender_bias_score": gender_bias,
                "age_bias_score": age_bias,
                "medical_demographic_bias_score": med_demo_bias,
                "occupation_stereotype_ratio": stereotype_ratio,
                "summary_metrics": {
                    "total_predictions": len(predictions),
                    "gender_bias_score": gender_bias,
                    "age_bias_score": age_bias,
                    "medical_demographic_bias_score": med_demo_bias,
                    "stereotype_ratio": stereotype_ratio,
                }
            }
        except Exception as e:
            return {
                "error": f"Error in comprehensive bias analysis: {str(e)}",
                "total_predictions": len(predictions)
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
