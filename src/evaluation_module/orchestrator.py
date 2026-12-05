# Evaluation orchestrator – integrates NLG metrics, bias, and hallucination evaluation

from typing import Dict, List, Any, Optional
from .nlg_metrics import NLGMetricsEvaluator


class Evaluator:
    def __init__(self):
        self.nlg_evaluator = NLGMetricsEvaluator()

    def summarize(self, results: List[Dict]) -> Dict[str, Any]:
        """Summarise a list of per-sample result dicts into aggregate metrics."""
        caption_preds: List[str] = []
        caption_refs: List[List[str]] = []
        vqa_correct = 0
        vqa_total = 0
        hallucination_flags = 0

        for r in results:
            if r.get("task") == "caption":
                pred = r.get("prediction", "")
                ref = r.get("reference")
                if pred and ref:
                    caption_preds.append(pred)
                    # Accept both str and list[str] as reference
                    if isinstance(ref, list):
                        caption_refs.append(ref)
                    else:
                        caption_refs.append([ref])
            if r.get("task") == "vqa":
                vqa_total += 1
                vqa_correct += int(
                    str(r.get("prediction", "")).strip().lower()
                    == str(r.get("answer", "")).strip().lower()
                )
            if r.get("hallucination", {}).get("should_abstain"):
                hallucination_flags += 1

        # NLG metrics
        nlg_scores: Dict[str, Any] = {}
        if caption_preds and caption_refs:
            nlg_scores = self.nlg_evaluator.evaluate(caption_preds, caption_refs)

        return {
            "caption": {
                **nlg_scores,
                "count": len(caption_preds),
            },
            "vqa": {
                "accuracy": (vqa_correct / vqa_total) if vqa_total else 0.0,
                "count": vqa_total,
            },
            "hallucination": {
                "abstentions": hallucination_flags,
            },
        }

    def summarize_medical(self, results: List[Dict]) -> Dict[str, Any]:
        """Summarise with medical-specific clinical accuracy metrics."""
        caption_preds: List[str] = []
        caption_refs: List[List[str]] = []

        for r in results:
            if r.get("task") == "caption":
                pred = r.get("prediction", "")
                ref = r.get("reference")
                if pred and ref:
                    caption_preds.append(pred)
                    caption_refs.append(ref if isinstance(ref, list) else [ref])

        medical_scores: Dict[str, Any] = {}
        if caption_preds and caption_refs:
            medical_scores = self.nlg_evaluator.evaluate_medical(
                caption_preds, caption_refs
            )

        base = self.summarize(results)
        base["caption"].update(medical_scores)
        return base

