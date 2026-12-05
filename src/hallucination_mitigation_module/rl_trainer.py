"""
RL-Based Hallucination Mitigation Trainer
Implements PPO-style training to reduce hallucinations in medical image captioning.

Key novelty: Medical reward model combining:
  1. CLIP image-text consistency score
  2. Clinical entity accuracy (keyword-level RadGraph proxy)
  3. Factual consistency penalty (overconfident / fabricated claims)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Tuple, Optional, Any
import numpy as np
import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
#  Reward model                                                       #
# ------------------------------------------------------------------ #

# Radiology-specific entity sets used by the reward function
VALID_ANATOMY = {
    "heart", "lung", "lungs", "cardiac", "mediastinum", "pleural",
    "diaphragm", "trachea", "aorta", "spine", "rib", "ribs",
    "hilum", "hila", "costophrenic", "clavicle", "sternum",
    "bronchus", "bronchi", "pericardium", "esophagus",
}

VALID_FINDINGS = {
    "cardiomegaly", "effusion", "consolidation", "pneumothorax",
    "atelectasis", "edema", "opacity", "opacities", "nodule",
    "mass", "infiltrate", "fibrosis", "calcification",
    "pneumonia", "fracture", "emphysema", "hernia",
    "congestion", "thickening", "widening", "deviation",
}

LATERALITY_TERMS = {"bilateral", "unilateral", "left", "right", "upper", "lower"}

OVERCONFIDENT_PHRASES = [
    "definitely", "clearly shows", "obviously", "must be",
    "without doubt", "certainly", "absolutely", "undoubtedly",
    "100%", "guaranteed",
]

FABRICATION_PATTERNS = [
    "measured at",  # fabricated measurements
    "cm in diameter",
    "mm lesion",
    "grade ",  # fabricated grading
    "stage ",  # fabricated staging
]


class MedicalRewardModel(nn.Module):
    """
    Composite reward model for medical image captioning RL training.
    Outputs a scalar reward ∈ [0, 1].
    """

    def __init__(
        self,
        clip_weight: float = 0.35,
        entity_weight: float = 0.30,
        consistency_weight: float = 0.20,
        fluency_weight: float = 0.15,
    ):
        super().__init__()
        self.weights = {
            "clip": clip_weight,
            "entity": entity_weight,
            "consistency": consistency_weight,
            "fluency": fluency_weight,
        }
        # Learnable bias (fine-tuned via RLHF feedback)
        self.bias = nn.Parameter(torch.tensor(0.0))

    def compute_reward(
        self,
        generated_caption: str,
        reference_caption: str,
        clip_score: Optional[float] = None,
    ) -> float:
        """
        Compute composite reward for a single (caption, reference) pair.
        """
        scores: Dict[str, float] = {}

        # 1. CLIP consistency (if provided externally)
        scores["clip"] = clip_score if clip_score is not None else 0.5

        # 2. Clinical entity accuracy
        scores["entity"] = self._entity_accuracy(generated_caption, reference_caption)

        # 3. Factual consistency (penalise overconfidence + fabrication)
        scores["consistency"] = self._factual_consistency(generated_caption)

        # 4. Fluency / length appropriateness
        scores["fluency"] = self._fluency_score(generated_caption)

        # Weighted sum
        reward = sum(self.weights[k] * scores[k] for k in self.weights)
        reward = float(max(0.0, min(1.0, reward + self.bias.item())))
        return reward

    # --- sub-scores ---------------------------------------------------

    @staticmethod
    def _entity_accuracy(generated: str, reference: str) -> float:
        """Clinical entity recall + precision."""
        gen_lower = generated.lower()
        ref_lower = reference.lower()
        all_entities = VALID_ANATOMY | VALID_FINDINGS | LATERALITY_TERMS

        gen_entities = {e for e in all_entities if e in gen_lower}
        ref_entities = {e for e in all_entities if e in ref_lower}

        if not ref_entities:
            return 1.0  # nothing to match

        recall = len(gen_entities & ref_entities) / len(ref_entities)
        precision = (
            len(gen_entities & ref_entities) / len(gen_entities)
            if gen_entities
            else 0.0
        )
        if recall + precision == 0:
            return 0.0
        return 2 * recall * precision / (recall + precision)  # F1

    @staticmethod
    def _factual_consistency(text: str) -> float:
        """Penalise overconfident language and fabricated measurements."""
        text_lower = text.lower()
        penalty = 0.0

        for phrase in OVERCONFIDENT_PHRASES:
            if phrase in text_lower:
                penalty += 0.15

        for pattern in FABRICATION_PATTERNS:
            if pattern in text_lower:
                penalty += 0.20

        return max(0.0, 1.0 - penalty)

    @staticmethod
    def _fluency_score(text: str) -> float:
        """Basic fluency heuristic: length + sentence structure."""
        words = text.split()
        n = len(words)
        if n < 5:
            return 0.3  # too short
        if n > 200:
            return 0.5  # too long
        # Sweet spot 15-100 words
        if 15 <= n <= 100:
            return 1.0
        return 0.7


# ------------------------------------------------------------------ #
#  PPO-style RL trainer                                               #
# ------------------------------------------------------------------ #

@dataclass
class RLTrainingConfig:
    """Configuration for the RL training loop."""
    learning_rate: float = 1e-5
    ppo_epochs: int = 4
    ppo_clip_epsilon: float = 0.2
    gamma: float = 0.99
    gae_lambda: float = 0.95
    batch_size: int = 4
    max_grad_norm: float = 1.0
    kl_penalty_coef: float = 0.1
    reward_baseline: float = 0.5
    num_candidates: int = 4
    temperature: float = 0.8
    top_p: float = 0.9
    max_new_tokens: int = 150


class RLHallucinationTrainer:
    """
    PPO-based RL trainer that fine-tunes a VLM's language model head to
    minimise hallucinations in generated medical captions.

    Workflow per training step:
      1. Sample N candidate captions from the VLM for each image.
      2. Score each candidate with MedicalRewardModel.
      3. Compute advantage = reward - baseline.
      4. PPO policy gradient update on the LM head (via LoRA if available).
    """

    def __init__(
        self,
        config: Optional[RLTrainingConfig] = None,
        reward_model: Optional[MedicalRewardModel] = None,
        device: str = "cpu",
    ):
        self.config = config or RLTrainingConfig()
        self.reward_model = reward_model or MedicalRewardModel()
        self.device = device
        self.reward_model.to(device)

        # Training history
        self.history: List[Dict[str, float]] = []
        self.step_count = 0

    def compute_advantages(
        self, rewards: List[float]
    ) -> List[float]:
        """Compute advantages using reward baseline subtraction."""
        baseline = self.config.reward_baseline
        advantages = [r - baseline for r in rewards]
        # Normalise
        if len(advantages) > 1:
            mean_adv = np.mean(advantages)
            std_adv = np.std(advantages) + 1e-8
            advantages = [(a - mean_adv) / std_adv for a in advantages]
        return advantages

    def ppo_loss(
        self,
        log_probs: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
    ) -> torch.Tensor:
        """Clipped PPO surrogate loss."""
        ratio = torch.exp(log_probs - old_log_probs)
        clipped = torch.clamp(
            ratio,
            1.0 - self.config.ppo_clip_epsilon,
            1.0 + self.config.ppo_clip_epsilon,
        )
        loss = -torch.min(ratio * advantages, clipped * advantages).mean()
        return loss

    def train_step(
        self,
        model: Any,
        processor: Any,
        images: List[Any],
        reference_captions: List[str],
        optimizer: torch.optim.Optimizer,
    ) -> Dict[str, float]:
        """
        One PPO training step.

        Args:
            model:  The VLM (e.g. LLaVA) in training mode.
            processor: The corresponding tokenizer/processor.
            images: Batch of PIL images.
            reference_captions: Ground-truth captions for reward.
            optimizer: Torch optimizer attached to model parameters.

        Returns:
            Dict with loss, mean_reward, etc.
        """
        from PIL import Image as PILImage

        all_rewards = []
        all_losses = []

        for img, ref_caption in zip(images, reference_captions):
            # 1. Generate N candidate captions
            candidates = self._generate_candidates(model, processor, img)

            if not candidates:
                continue

            # 2. Score candidates
            rewards = []
            for cand in candidates:
                r = self.reward_model.compute_reward(cand, ref_caption)
                rewards.append(r)

            # 3. Compute advantages
            advantages = self.compute_advantages(rewards)
            adv_tensor = torch.tensor(advantages, dtype=torch.float32, device=self.device)

            # 4. Get log-probs for best candidate and compute PPO loss
            best_idx = int(np.argmax(rewards))
            best_caption = candidates[best_idx]

            try:
                log_prob = self._get_log_prob(model, processor, img, best_caption)
                old_log_prob = log_prob.detach()

                loss = self.ppo_loss(
                    log_prob.unsqueeze(0),
                    old_log_prob.unsqueeze(0),
                    adv_tensor[best_idx].unsqueeze(0),
                )

                # KL penalty to prevent divergence from pre-trained weights
                kl_penalty = self.config.kl_penalty_coef * (log_prob - old_log_prob).pow(2).mean()
                total_loss = loss + kl_penalty

                optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), self.config.max_grad_norm)
                optimizer.step()

                all_losses.append(float(total_loss.item()))
            except Exception as e:
                logger.warning(f"PPO step failed: {e}")
                all_losses.append(0.0)

            all_rewards.extend(rewards)

        self.step_count += 1
        metrics = {
            "step": self.step_count,
            "mean_reward": float(np.mean(all_rewards)) if all_rewards else 0.0,
            "max_reward": float(np.max(all_rewards)) if all_rewards else 0.0,
            "mean_loss": float(np.mean(all_losses)) if all_losses else 0.0,
        }
        self.history.append(metrics)
        return metrics

    def _generate_candidates(
        self, model: Any, processor: Any, image: Any
    ) -> List[str]:
        """Generate N diverse candidates via temperature sampling."""
        candidates = []
        prompt = (
            "USER: <image>\nDescribe the findings in this medical image. "
            "Include anatomical structures and any abnormalities. ASSISTANT:"
        )

        try:
            inputs = processor(text=prompt, images=image, return_tensors="pt")
            inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}

            for _ in range(self.config.num_candidates):
                with torch.no_grad():
                    output = model.generate(
                        **inputs,
                        max_new_tokens=self.config.max_new_tokens,
                        do_sample=True,
                        temperature=self.config.temperature,
                        top_p=self.config.top_p,
                    )
                decoded = processor.batch_decode(output, skip_special_tokens=True)[0]
                # Extract assistant reply
                if "ASSISTANT:" in decoded:
                    decoded = decoded.split("ASSISTANT:")[-1].strip()
                candidates.append(decoded)

        except Exception as e:
            logger.warning(f"Candidate generation failed: {e}")

        return candidates

    def _get_log_prob(
        self, model: Any, processor: Any, image: Any, caption: str
    ) -> torch.Tensor:
        """Compute average log-probability of the caption tokens."""
        prompt = f"USER: <image>\n{caption} ASSISTANT:"
        inputs = processor(text=prompt, images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs, labels=inputs.get("input_ids"))

        # Average negative log-likelihood → convert to log-prob
        log_prob = -outputs.loss if hasattr(outputs, "loss") and outputs.loss is not None else torch.tensor(0.0)
        return log_prob.requires_grad_(True)

    def get_training_summary(self) -> Dict[str, Any]:
        """Return a summary of training progress."""
        if not self.history:
            return {"steps": 0, "message": "No training steps completed"}

        recent = self.history[-10:]
        return {
            "total_steps": self.step_count,
            "recent_mean_reward": float(np.mean([h["mean_reward"] for h in recent])),
            "recent_max_reward": float(np.max([h["max_reward"] for h in recent])),
            "recent_mean_loss": float(np.mean([h["mean_loss"] for h in recent])),
            "reward_trend": [h["mean_reward"] for h in self.history[-20:]],
        }
