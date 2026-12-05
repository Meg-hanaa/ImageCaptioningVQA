"""
Shared checks for captions loaded from results/<model>_iu_captions.json.

Model wrappers return placeholder strings instead of raising when something goes
wrong (e.g. "[BLIP-2 model not available - please check console for errors]").
Those placeholders must never be scored: they contain no medical findings, so
Medical-CHAIR rates them as "zero hallucinations, precision 1.0" and the bias
metrics rate them as "unbiased".
"""

from typing import Dict, Tuple

ERROR_MARKERS = (
    "not available",
    "[error",
    "error generating",
    "clip error",
    "no suitable model",
    "unable to generate a description",
)


def is_error_caption(caption: str) -> bool:
    c = (caption or "").strip().lower()
    return (not c) or any(m in c for m in ERROR_MARKERS)


def split_valid_captions(captions: Dict[str, str]) -> Tuple[Dict[str, str], int]:
    """Return ({image_id: caption} without placeholders, number of placeholders removed)."""
    valid = {k: v for k, v in captions.items() if not is_error_caption(v)}
    return valid, len(captions) - len(valid)


def check_captions_or_exit(captions: Dict[str, str], model_name: str, max_error_rate: float = 0.1):
    """Drop placeholder captions; raise SystemExit-style RuntimeError if too many are bad."""
    valid, n_bad = split_valid_captions(captions)
    if n_bad:
        rate = n_bad / max(len(captions), 1)
        example = next(v for v in captions.values() if is_error_caption(v))
        msg = (f"[{model_name}] {n_bad}/{len(captions)} captions are error placeholders "
               f"(e.g. {example[:100]!r}).")
        if rate > max_error_rate:
            raise RuntimeError(msg + " Re-run evaluate_all_models.py once the model loads correctly.")
        print("  WARNING: " + msg + " They are excluded from scoring.")
    return valid
