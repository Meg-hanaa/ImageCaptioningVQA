# Hallucination mitigation stubs

from typing import List


class InferenceTimeFilter:
    def __init__(self, abstention_threshold: float = 0.25):
        self.abstention_threshold = abstention_threshold

    def rerank(self, candidates: List[str], scores: List[float]) -> str:
        if not candidates:
            return "Insufficient visual evidence."
        best_index = max(range(len(candidates)), key=lambda i: scores[i])
        return candidates[best_index] if scores[best_index] >= self.abstention_threshold else "Insufficient visual evidence."
