"""
Report service: the logic behind the VISION interface, kept separate from the UI.

Pipeline for one chest X-ray:
  1. generate_report()  - a vision-language model writes the report
  2. analyse_report()   - split into sentences, extract (non-negated) findings
  3.                      - optionally ground each finding against the image with
                          BioViL-T: supported if the image is closer to "<finding>"
                          than to "no <finding>", otherwise flagged
  4. verified text      - the report with flagged sentences removed
"""

from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for p in (PROJECT_ROOT, PROJECT_ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from evaluate_chair import MEDICAL_VOCAB, extract_medical_findings  # noqa: E402
from src.evaluation_module.caption_checks import is_error_caption  # noqa: E402

# key -> (label shown in UI, one-line hardware note)
MODELS: Dict[str, Tuple[str, str]] = {
    "moondream": ("Moondream2", "1.8B parameters. Runs on CPU."),
    "blip2": ("BLIP-2 (Flan-T5-XL)", "3.9B parameters. GPU recommended; 8-bit on 6 GB cards."),
    "clip": ("CLIP retrieval", "Ranks standard report sentences. Fast baseline."),
}

_NORMAL_HINTS = re.compile(
    r"\b(normal|clear|unremarkable|intact|within normal limits|no acute|no evidence|"
    r"no focal|no pleural|no pneumothorax|negative)\b"
)


@dataclass
class Sentence:
    text: str
    findings: List[str] = field(default_factory=list)
    # supported | flagged | unchecked | normal | other
    status: str = "other"


@dataclass
class Analysis:
    sentences: List[Sentence]
    finding_scores: Dict[str, Tuple[float, float]]  # finding -> (score "x", score "no x")
    grounding_note: str = ""

    @property
    def flagged(self) -> List[Sentence]:
        return [s for s in self.sentences if s.status == "flagged"]

    @property
    def verified_text(self) -> str:
        return " ".join(s.text for s in self.sentences if s.status != "flagged")


# ------------------------------------------------------------------ #
#  Models                                                            #
# ------------------------------------------------------------------ #

_selector = None
_biovil = None


def _get_selector():
    global _selector
    if _selector is None:
        from src.vlm_core_module.model_selector import ModelSelector
        _selector = ModelSelector()
    return _selector


def device_label() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return f"GPU: {torch.cuda.get_device_name(0)}"
    except Exception:
        pass
    return "CPU only (install CUDA PyTorch to use your GPU)"


def generate_report(image: Image.Image, model_key: str) -> Tuple[str, Optional[str]]:
    """Return (report_text, error_message)."""
    selector = _get_selector()
    try:
        selector.set_model(model_key, strict=True)
    except RuntimeError as e:
        return "", str(e)

    image = image.convert("RGB")
    wrapper = selector.models[model_key]
    try:
        if model_key == "clip":
            text = wrapper.generate_medical_caption(image)
        elif model_key == "llava_med":
            text = wrapper.generate_medical_report(image)
        elif model_key == "moondream":
            text = wrapper.generate_caption(image, use_medical_prompt=True)
        else:  # blip2: medical prompt is its default
            text = wrapper.generate_caption(image)
    except Exception as e:  # pragma: no cover - surfaced in the UI
        return "", f"{type(e).__name__}: {e}"

    if is_error_caption(text):
        return "", text.strip("[]")
    return text.strip(), None


def answer_question(image: Image.Image, question: str, model_key: str) -> Tuple[str, Optional[str]]:
    selector = _get_selector()
    try:
        selector.set_model(model_key, strict=True)
    except RuntimeError as e:
        return "", str(e)
    answer = selector.answer_question(image.convert("RGB"), question, model_name=model_key)
    if is_error_caption(answer):
        return "", answer.strip("[]")
    return answer.strip(), None


def _get_biovil():
    global _biovil
    if _biovil is None:
        from src.vlm_core_module.biovil import BioViLWrapper
        _biovil = BioViLWrapper()
    return _biovil


# ------------------------------------------------------------------ #
#  Analysis                                                          #
# ------------------------------------------------------------------ #

def split_sentences(text: str) -> List[str]:
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text.strip()) if p.strip()]
    return [p[0].upper() + p[1:] for p in parts]  # sentence case for display


def analyse_report(text: str, image: Optional[Image.Image], check_image: bool) -> Analysis:
    sentences: List[Sentence] = []
    for raw in split_sentences(text):
        found = sorted(extract_medical_findings(raw) - {"normal"})
        s = Sentence(text=raw, findings=found)
        if not found:
            s.status = "normal" if _NORMAL_HINTS.search(raw.lower()) else "other"
        sentences.append(s)

    all_findings = sorted({f for s in sentences for f in s.findings})
    scores: Dict[str, Tuple[float, float]] = {}
    note = ""

    if all_findings and check_image and image is not None:
        biovil = _get_biovil()
        if biovil.is_available():
            for finding in all_findings:
                phrase = MEDICAL_VOCAB.get(finding, [finding.replace("_", " ")])[0]
                r = biovil.score_findings(image, [phrase, f"no {phrase}"])
                if r:
                    scores[finding] = (r.get(phrase, 0.0), r.get(f"no {phrase}", 0.0))
        else:
            note = ("Image check unavailable: "
                    f"{getattr(biovil, '_failure_reason', '') or 'BioViL-T could not be loaded'}")
    elif all_findings and not check_image:
        note = "Image check is off, so findings are listed but not verified."

    for s in sentences:
        if not s.findings:
            continue
        if not scores:
            s.status = "unchecked"
        elif any(f in scores and scores[f][0] <= scores[f][1] for f in s.findings):
            s.status = "flagged"
        else:
            s.status = "supported"

    return Analysis(sentences=sentences, finding_scores=scores, grounding_note=note)


# ------------------------------------------------------------------ #
#  Evaluation results (Results tab)                                  #
# ------------------------------------------------------------------ #

DISPLAY = {
    "blip2": "BLIP-2",
    "clip": "CLIP retrieval",
    "llava_med": "LLaVA-Med",
    "moondream": "Moondream2",
}


def _load(path: Path) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


def load_results(results_dir: Optional[str] = None) -> List[dict]:
    """One row per model with valid NLG metrics; failed runs are left out."""
    rd = Path(results_dir or os.environ.get("VISION_RESULTS_DIR", PROJECT_ROOT / "results"))
    nlg = _load(rd / "nlg_metrics.json")
    chair = _load(rd / "chair_scores.json")
    rows = []
    for key, m in nlg.items():
        if not isinstance(m, dict) or "error" in m or "BLEU_1" not in m:
            continue
        c = chair.get(key, {}) if isinstance(chair.get(key), dict) else {}
        rows.append({
            "Model": DISPLAY.get(key, key),
            "Checkpoint": m.get("checkpoint", ""),
            "Samples": m.get("num_samples", ""),
            "BLEU-1": m.get("BLEU_1"),
            "BLEU-4": m.get("BLEU_4"),
            "METEOR": m.get("METEOR"),
            "ROUGE-L": m.get("ROUGE_L"),
            "CIDEr": m.get("CIDEr"),
            "Clinical F1": m.get("clinical_entity_f1"),
            "CHAIR-i": c.get("Medical_CHAIR_I"),
            "CHAIR-s": c.get("Medical_CHAIR_S"),
        })
    mit = _load(rd / "blip2_mitigated_metrics.json")
    if mit and "BLEU_1" in mit:
        mc = _load(rd / "blip2_mitigated_chair.json")
        mode = mit.get("mitigation_mode", "oracle")
        rows.append({
            "Model": "BLIP-2 + image-grounded check" if mode == "image"
                     else "BLIP-2 + oracle filter (upper bound)",
            "Checkpoint": "", "Samples": mit.get("num_samples", ""),
            "BLEU-1": mit.get("BLEU_1"), "BLEU-4": mit.get("BLEU_4"),
            "METEOR": mit.get("METEOR"), "ROUGE-L": mit.get("ROUGE_L"),
            "CIDEr": mit.get("CIDEr"), "Clinical F1": mit.get("clinical_entity_f1"),
            "CHAIR-i": mc.get("Medical_CHAIR_I"),
            "CHAIR-s": mc.get("Medical_CHAIR_S"),
        })
    return rows


def example_images(limit: int = 4) -> List[str]:
    """A few IU X-ray test images for one-click examples (if the dataset is present)."""
    d = PROJECT_ROOT / "data" / "medical" / "iu" / "images" / "images_normalized"
    if not d.is_dir():
        return []
    files = sorted(f for f in os.listdir(d) if f.lower().endswith(".png"))
    # take frontal views ("-1001") from the end of the list (= the test split)
    frontal = [f for f in files if f.endswith("-1001.dcm.png")]
    return [str(d / f) for f in frontal[-limit:]]
