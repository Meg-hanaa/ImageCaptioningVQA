"""
NLG Metrics Evaluator for Image Captioning
Provides BLEU-1/2/3/4, METEOR, ROUGE-L, CIDEr via pycocoevalcap,
plus medical-specific clinical accuracy metrics.
"""

import os
import json
import tempfile
import logging
from typing import Dict, List, Optional, Any
from collections import defaultdict

logger = logging.getLogger(__name__)


class NLGMetricsEvaluator:
    """
    Wraps pycocoevalcap to compute standard NLG captioning metrics.
    Also provides medical-specific evaluation via keyword entity matching.
    """

    def __init__(self):
        self._scorers = None
        self._nltk_ready = False

    def _ensure_nltk(self) -> None:
        """Download required NLTK data once."""
        if self._nltk_ready:
            return
        try:
            import nltk
            for resource in ["punkt", "punkt_tab", "wordnet", "omw-1.4"]:
                try:
                    nltk.data.find(f"tokenizers/{resource}" if "punkt" in resource else f"corpora/{resource}")
                except LookupError:
                    nltk.download(resource, quiet=True)
            self._nltk_ready = True
        except ImportError:
            logger.warning("NLTK not installed – METEOR will be unavailable")

    def _get_scorers(self) -> List:
        """Lazy-init pycocoevalcap scorers."""
        if self._scorers is not None:
            return self._scorers

        self._ensure_nltk()
        scorers = []

        try:
            from pycocoevalcap.bleu.bleu import Bleu
            scorers.append(("BLEU", Bleu(4)))
        except ImportError:
            logger.warning("pycocoevalcap.bleu not available")

        try:
            from pycocoevalcap.meteor.meteor import Meteor
            scorers.append(("METEOR", Meteor()))
        except (ImportError, FileNotFoundError):
            logger.warning("METEOR not available (requires nltk + java)")

        try:
            from pycocoevalcap.rouge.rouge import Rouge
            scorers.append(("ROUGE_L", Rouge()))
        except ImportError:
            logger.warning("ROUGE not available")

        try:
            from pycocoevalcap.cider.cider import Cider
            scorers.append(("CIDEr", Cider()))
        except ImportError:
            logger.warning("CIDEr not available")

        self._scorers = scorers
        return scorers

    # ------------------------------------------------------------------
    # Main evaluation
    # ------------------------------------------------------------------
    def evaluate(
        self,
        predictions: List[str],
        references: List[List[str]],
    ) -> Dict[str, float]:
        """
        Evaluate predictions against references using standard NLG metrics.

        Args:
            predictions: List of generated captions (one per image).
            references:  List of reference caption lists (multiple refs per image).

        Returns:
            Dict of metric_name → score (e.g. {"BLEU_1": 0.32, "CIDEr": 0.85}).
        """
        if not predictions or not references:
            return {"error": "Empty predictions or references"}

        assert len(predictions) == len(references), (
            f"Mismatch: {len(predictions)} predictions vs {len(references)} references"
        )

        # Build pycocoevalcap-compatible dicts  {image_id: [caption]}
        gts: Dict[int, List[str]] = {}
        res: Dict[int, List[str]] = {}

        for idx, (pred, refs) in enumerate(zip(predictions, references)):
            gts[idx] = refs
            res[idx] = [pred]

        scores: Dict[str, float] = {}
        scorers = self._get_scorers()

        for name, scorer in scorers:
            try:
                score, _ = scorer.compute_score(gts, res)
                if name == "BLEU":
                    for i, s in enumerate(score):
                        scores[f"BLEU_{i + 1}"] = round(float(s), 4)
                else:
                    scores[name] = round(float(score), 4)
            except Exception as e:
                logger.warning(f"Scorer {name} failed: {e}")
                if name == "BLEU":
                    for i in range(4):
                        scores[f"BLEU_{i + 1}"] = 0.0
                else:
                    scores[name] = 0.0

        return scores

    # ------------------------------------------------------------------
    # Medical-specific evaluation
    # ------------------------------------------------------------------
    def evaluate_medical(
        self,
        predictions: List[str],
        references: List[List[str]],
    ) -> Dict[str, Any]:
        """
        Standard NLG metrics + medical-specific clinical accuracy.

        Clinical accuracy is approximated by keyword-level entity recall
        over common radiology finding terms.
        """
        # Standard metrics
        nlg_scores = self.evaluate(predictions, references)

        # Clinical entity recall
        clinical_entities = {
            # Anatomical structures
            "heart", "lung", "lungs", "cardiac", "mediastinum", "pleural",
            "diaphragm", "trachea", "aorta", "spine", "rib", "ribs",
            "hilum", "hila", "costophrenic",
            # Common findings
            "cardiomegaly", "effusion", "consolidation", "pneumothorax",
            "atelectasis", "edema", "opacity", "opacities", "nodule",
            "mass", "infiltrate", "fibrosis", "calcification",
            "pneumonia", "fracture", "emphysema",
            # Descriptors
            "bilateral", "unilateral", "left", "right", "upper", "lower",
            "normal", "abnormal", "enlarged", "clear",
        }

        entity_recalls = []
        entity_precisions = []

        for pred, refs in zip(predictions, references):
            pred_lower = pred.lower()
            pred_entities = {e for e in clinical_entities if e in pred_lower}

            # Gather entities from all references
            ref_entities = set()
            for ref in refs:
                ref_lower = ref.lower()
                ref_entities.update(e for e in clinical_entities if e in ref_lower)

            if ref_entities:
                recall = len(pred_entities & ref_entities) / len(ref_entities)
                entity_recalls.append(recall)
            if pred_entities:
                precision = len(pred_entities & ref_entities) / len(pred_entities)
                entity_precisions.append(precision)

        avg_recall = sum(entity_recalls) / max(1, len(entity_recalls))
        avg_precision = sum(entity_precisions) / max(1, len(entity_precisions))
        f1 = (
            2 * avg_precision * avg_recall / max(1e-8, avg_precision + avg_recall)
        )

        medical_scores = {
            "clinical_entity_recall": round(avg_recall, 4),
            "clinical_entity_precision": round(avg_precision, 4),
            "clinical_entity_f1": round(f1, 4),
        }

        return {**nlg_scores, **medical_scores}

    # ------------------------------------------------------------------
    # Convenience: evaluate from file
    # ------------------------------------------------------------------
    def evaluate_from_json(self, results_path: str) -> Dict[str, Any]:
        """Load predictions/references from a JSON file and evaluate."""
        with open(results_path, "r") as f:
            data = json.load(f)
        predictions = data.get("predictions", [])
        references = data.get("references", [])
        return self.evaluate(predictions, references)
