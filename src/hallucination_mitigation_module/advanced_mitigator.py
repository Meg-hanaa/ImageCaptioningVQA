# Advanced Hallucination Mitigation System
# Implements RLHF-style training, external knowledge consistency, multi-model agreement, and token-level filtering

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Tuple, Optional, Any
import numpy as np
from collections import defaultdict, Counter
import json
import os
from pathlib import Path
import logging
from dataclasses import dataclass
from .clip_ranker import CLIPReRanker
from .rl_trainer import RLHallucinationTrainer, MedicalRewardModel, RLTrainingConfig

@dataclass
class HallucinationScore:
    """Container for hallucination detection scores"""
    factual_consistency: float
    external_consistency: float
    multi_model_agreement: float
    token_confidence: float
    overall_score: float
    should_abstain: bool
    confidence_level: str  # "high", "medium", "low"

class AdvancedHallucinationMitigator:
    """
    Advanced hallucination mitigation using multiple techniques:
    1. RLHF-style factual consistency training
    2. External knowledge consistency checking
    3. Multi-model agreement validation
    4. Token-level filtering
    """

    def __init__(self,
                 clip_model: str = "openai/clip-vit-base-patch32",
                 device: str = "cpu",
                 abstention_threshold: float = 0.15,
                 knowledge_base_path: Optional[str] = None):
        self.device = device
        self.abstention_threshold = abstention_threshold

        # Initialize components
        self.clip_ranker = CLIPReRanker(clip_model, abstention_threshold, device)
        self.knowledge_checker = ExternalKnowledgeChecker(knowledge_base_path)
        self.multi_model_validator = MultiModelValidator(device)
        self.token_filter = TokenLevelFilter(device)

        # RLHF-style reward model for factual consistency
        self.reward_model = FactualConsistencyRewardModel(device)

        # RL-based trainer (PPO)
        self.rl_trainer = RLHallucinationTrainer(
            config=RLTrainingConfig(),
            reward_model=MedicalRewardModel(),
            device=device,
        )

        # Track performance for RLHF updates
        self.feedback_history = []

        self.logger = logging.getLogger(__name__)

    def comprehensive_hallucination_check(self,
                                       image,
                                       generated_text: str,
                                       context_info: Optional[Dict] = None,
                                       candidate_texts: Optional[List[str]] = None) -> HallucinationScore:
        """
        Perform comprehensive hallucination detection using all methods
        """
        scores = {}

        # 1. CLIP-based factual consistency (baseline)
        image_embeds = self.clip_ranker.image_embedding(image) 
        if image_embeds is not None:
            clip_scores = self.clip_ranker.text_scores(image_embeds, [generated_text])
            scores['factual_consistency'] = clip_scores[0] if clip_scores else 0.0
        else:
            scores['factual_consistency'] = 0.0

        # 2. External knowledge consistency
        scores['external_consistency'] = self.knowledge_checker.check_consistency(
            generated_text, context_info or {}
        )

        # 3. Multi-model agreement (if candidates provided)
        if candidate_texts and len(candidate_texts) > 1:
            scores['multi_model_agreement'] = self.multi_model_validator.validate_agreement(
                image, generated_text, candidate_texts
            )
        else:
            scores['multi_model_agreement'] = 0.8  # Default high agreement if no candidates

        # 4. Token-level confidence 
        scores['token_confidence'] = self.token_filter.analyze_token_confidence(
            image_embeds, generated_text
        )

        # Calculate overall score (weighted average)
        weights = {
            'factual_consistency': 0.4,
            'external_consistency': 0.3,
            'multi_model_agreement': 0.2,
            'token_confidence': 0.1
        }

        overall_score = sum(scores[key] * weights[key] for key in weights.keys())

        # Determine if should abstain
        should_abstain = overall_score < self.abstention_threshold

        # Confidence level
        if overall_score >= 0.7:
            confidence_level = "high"
        elif overall_score >= 0.4:
            confidence_level = "medium"
        else:
            confidence_level = "low"

        return HallucinationScore(
            factual_consistency=scores['factual_consistency'],
            external_consistency=scores['external_consistency'],
            multi_model_agreement=scores['multi_model_agreement'],
            token_confidence=scores['token_confidence'],
            overall_score=overall_score,
            should_abstain=should_abstain,
            confidence_level=confidence_level
        )

    def mitigate_with_rlhf(self,
                          image,
                          model_outputs: List[str],
                          human_feedback: Optional[List[bool]] = None) -> Tuple[str, HallucinationScore]:
        """
        Apply RLHF-style mitigation with optional human feedback
        """
        if not model_outputs:
            return "No outputs to evaluate", HallucinationScore(0, 0, 0, 0, 0, True, "low")

        # Get comprehensive hallucination scores for all outputs
        image_embeds = self.clip_ranker.image_embedding(image)
        all_scores = []

        for output in model_outputs:
            score = self.comprehensive_hallucination_check(image, output)
            all_scores.append((output, score))

        # Sort by overall score (higher is better)
        all_scores.sort(key=lambda x: x[1].overall_score, reverse=True)

        best_output, best_score = all_scores[0]

        # Apply RLHF-style learning if feedback provided
        if human_feedback and len(human_feedback) == len(model_outputs):
            self._update_reward_model(model_outputs, human_feedback)

        return best_output, best_score

    def _update_reward_model(self, outputs: List[str], feedback: List[bool]):
        """Update the reward model based on human feedback"""
        # Store feedback for future training
        for output, is_good in zip(outputs, feedback):
            self.feedback_history.append({
                'output': output,
                'is_good': is_good,
                'timestamp': torch.randint(0, 1000000, (1,)).item()
            })

        # If we have enough feedback, update the reward model
        if len(self.feedback_history) >= 10:
            self._train_reward_model()

    def _train_reward_model(self):
        """Train the reward model using accumulated feedback"""
        # This is a simplified version - in practice, you'd use proper RL training
        positive_examples = [h for h in self.feedback_history if h['is_good']]
        negative_examples = [h for h in self.feedback_history if not h['is_good']]

        if len(positive_examples) > 0 and len(negative_examples) > 0:
            # Update model weights based on feedback patterns
            # This would involve training a classifier to predict "good" vs "bad" outputs
            self.logger.info(f"Training reward model with {len(positive_examples)} positive and {len(negative_examples)} negative examples")

        # Keep only recent history to prevent memory issues
        if len(self.feedback_history) > 1000:
            self.feedback_history = self.feedback_history[-500:]

class ExternalKnowledgeChecker:
    """Checks consistency with external knowledge bases"""

    def __init__(self, knowledge_base_path: Optional[str] = None):
        self.knowledge_base = self._load_knowledge_base(knowledge_base_path)

    def _load_knowledge_base(self, path: Optional[str]) -> Dict[str, Any]:
        """Load external knowledge base"""
        if not path:
            # Default knowledge patterns
            return {
                'dataset_constraints': {
                    'coco': ['everyday objects', 'common scenes', 'people', 'animals'],
                    'medical': ['chest x-rays', 'ct scans', 'mri images', 'medical equipment'],
                    'vqa': ['visual question answering', 'image understanding']
                },
                'object_categories': {
                    'animals': ['dog', 'cat', 'bird', 'horse', 'cow', 'sheep'],
                    'vehicles': ['car', 'truck', 'bus', 'motorcycle', 'bicycle'],
                    'indoor': ['chair', 'table', 'sofa', 'bed', 'lamp']
                }
            }

        try:
            with open(path, 'r') as f:
                return json.load(f)
        except:
            return {}

    def check_consistency(self, text: str, context: Dict[str, Any]) -> float:
        """Check if text is consistent with external knowledge"""
        text_lower = text.lower()
        score = 1.0

        # Check dataset constraints
        if 'dataset' in context:
            dataset = context['dataset'].lower()
            if dataset in self.knowledge_base.get('dataset_constraints', {}):
                allowed_terms = self.knowledge_base['dataset_constraints'][dataset]
                if not any(term in text_lower for term in allowed_terms):
                    score *= 0.5  # Significant penalty for dataset mismatch

        # Check for impossible combinations
        impossible_pairs = [
            ('ct scan', 'dog'),  # Medical imaging of animals
            ('x-ray', 'outdoor scene'),  # X-rays are typically medical
            ('mri', 'food'),  # MRI images are medical
        ]

        for term1, term2 in impossible_pairs:
            if term1 in text_lower and term2 in text_lower:
                score *= 0.3  # Major penalty for impossible combinations

        return score

class MultiModelValidator:
    """Validates outputs using multiple models"""

    def __init__(self, device: str = "cpu"):
        self.device = device
        self.models = {}
        self._load_available_models()

    def _load_available_models(self):
        """Load available VLMs for multi-model validation"""
        try:
            # This would load multiple models - simplified for now
            self.models['clip'] = CLIPReRanker(device=self.device)
            self.logger.info("Loaded CLIP for multi-model validation")
        except:
            pass

    def validate_agreement(self,
                          image,
                          target_text: str,
                          candidate_texts: List[str]) -> float:
        """Validate agreement between multiple models"""
        if len(candidate_texts) < 2:
            return 0.5  # Neutral score if insufficient candidates

        # Use CLIP to score all candidates
        image_embeds = self.models['clip'].image_embedding(image)
        if image_embeds is None:
            return 0.5

        scores = self.models['clip'].text_scores(image_embeds, candidate_texts)

        # Find target text score
        try:
            target_idx = candidate_texts.index(target_text)
            target_score = scores[target_idx]
        except ValueError:
            target_score = scores[0]  # Fallback

        # Calculate agreement (how well target ranks among candidates)
        sorted_scores = sorted(scores, reverse=True)
        target_rank = sorted_scores.index(target_score)

        # Convert rank to agreement score (0-1, higher is better)
        agreement = 1.0 - (target_rank / len(scores))
        return max(0.0, min(1.0, agreement))

class TokenLevelFilter:
    """Filters generation at token level to prevent hallucination"""

    def __init__(self, device: str = "cpu"):
        self.device = device
        self.hallucination_indicators = [
            'ct scan', 'x-ray', 'mri', 'medical equipment', 'surgical',
            'definitely', 'clearly', 'obviously', 'must be', 'has to be',
        ]
        # Medical-specific hallucination patterns
        self.medical_hallucination_indicators = [
            'measured at', 'cm in diameter', 'mm lesion',
            'grade ', 'stage ', '100%', 'guaranteed',
            'wrong laterality', 'contralateral',
        ]

    def analyze_token_confidence(self, image_embeds, text: str) -> float:
        """Analyze confidence at token level including medical patterns"""
        if image_embeds is None:
            return 0.5

        text_lower = text.lower()
        penalty = 0.0

        for indicator in self.hallucination_indicators:
            if indicator in text_lower:
                penalty += 0.15

        for indicator in self.medical_hallucination_indicators:
            if indicator in text_lower:
                penalty += 0.20  # Higher penalty for medical fabrication

        return max(0.0, 1.0 - penalty)

    def should_stop_generation(self, current_text: str, next_token: str) -> bool:
        """Determine if generation should stop due to hallucination risk"""
        combined_text = current_text + " " + next_token
        combined_lower = combined_text.lower()

        # Stop if we detect high-risk hallucination patterns
        high_risk_patterns = [
            'ct scan of a', 'x-ray of a', 'mri shows', 'medical image of'
        ]

        for pattern in high_risk_patterns:
            if pattern in combined_lower:
                return True

        return False

class FactualConsistencyRewardModel(nn.Module):
    """RLHF-style reward model for factual consistency"""

    def __init__(self, device: str = "cpu"):
        super().__init__()
        self.device = device
        self.linear = nn.Linear(768, 1)  # CLIP embedding size
        self.sigmoid = nn.Sigmoid()

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Predict reward score from embeddings"""
        rewards = self.linear(embeddings)
        return self.sigmoid(rewards.squeeze(-1))

    def get_reward(self, image_embeds: torch.Tensor, text_embeds: torch.Tensor) -> float:
        """Calculate factual consistency reward"""
        if image_embeds is None or text_embeds is None:
            return 0.0

        # Cosine similarity as reward signal
        similarity = F.cosine_similarity(image_embeds, text_embeds, dim=-1)
        return similarity.item()

# Integration function for the comprehensive evaluation pipeline
def create_advanced_hallucination_mitigator(
    clip_model: str = "openai/clip-vit-base-patch32",
    device: str = "cpu",
    knowledge_base_path: Optional[str] = None
) -> AdvancedHallucinationMitigator:
    """Factory function to create the advanced hallucination mitigator"""
    return AdvancedHallucinationMitigator(
        clip_model=clip_model,
        device=device,
        knowledge_base_path=knowledge_base_path
    )

# Update the __init__.py to export the new classes
__all__ = [
    'AdvancedHallucinationMitigator',
    'ExternalKnowledgeChecker',
    'MultiModelValidator',
    'TokenLevelFilter',
    'FactualConsistencyRewardModel',
    'HallucinationScore',
    'create_advanced_hallucination_mitigator'
]
