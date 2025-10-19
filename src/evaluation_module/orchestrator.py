# Evaluation orchestrator stub

from typing import Dict, List

def _bleu_1(reference: str, hypothesis: str) -> float:
    ref_tokens = reference.lower().split()
    hyp_tokens = hypothesis.lower().split()
    if not hyp_tokens:
        return 0.0
    ref_counts = {}
    for t in ref_tokens:
        ref_counts[t] = ref_counts.get(t, 0) + 1
    match = 0
    for t in hyp_tokens:
        if ref_counts.get(t, 0) > 0:
            match += 1
            ref_counts[t] -= 1
    return match / max(1, len(hyp_tokens))


class Evaluator:
    def __init__(self):
        pass

    def summarize(self, results: List[Dict]) -> Dict:
        caption_refs = []
        caption_hyps = []
        vqa_correct = 0
        vqa_total = 0
        hallucination_flags = 0
        for r in results:
            if r.get("task") == "caption":
                if r.get("reference") and r.get("prediction"):
                    caption_refs.append(r["reference"]) 
                    caption_hyps.append(r["prediction"]) 
            if r.get("task") == "vqa":
                vqa_total += 1
                vqa_correct += int(str(r.get("prediction", "")).strip().lower() == str(r.get("answer", "")).strip().lower())
            if r.get("hallucination", {}).get("should_abstain"):
                hallucination_flags += 1

        bleu_scores = []
        for ref, hyp in zip(caption_refs, caption_hyps):
            bleu_scores.append(_bleu_1(ref, hyp))

        return {
            "caption": {
                "bleu1_mean": sum(bleu_scores) / max(1, len(bleu_scores)),
                "count": len(bleu_scores),
            },
            "vqa": {
                "accuracy": (vqa_correct / vqa_total) if vqa_total else 0.0,
                "count": vqa_total,
            },
            "bias": {},
            "detail": {},
            "robustness": {},
            "hallucination": {
                "abstentions": hallucination_flags,
            },
        }
