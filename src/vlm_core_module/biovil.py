"""
BioViL-T Wrapper for Chest X-Ray Grounding & Similarity
Microsoft's BioViL-T (Biomedical Vision-Language pretraining with Temporal info)
is purpose-built for chest radiology — it scores image-text similarity against
clinical finding candidates rather than generating free-form captions.

Install: pip install hi-ml-multimodal
"""

import logging
import traceback
from typing import Optional, Dict, List, Tuple

from PIL import Image

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Default clinical finding candidates ─────────────────────────────────────
DEFAULT_FINDINGS: List[str] = [
    "bilateral pleural effusion",
    "cardiomegaly",
    "pulmonary edema",
    "pneumothorax",
    "consolidation in the right lower lobe",
    "normal chest x-ray with no acute findings",
    "interstitial opacities",
    "atelectasis",
    "hilar enlargement",
    "no pleural effusion",
    "right-sided pleural effusion",
    "left-sided pleural effusion",
    "perihilar infiltrates",
    "retrocardiac opacity",
    "vascular congestion",
]


class BioViLWrapper:
    """
    Wrapper around Microsoft's BioViL-T image-text inference engine.

    BioViL-T is a grounding / similarity model — it does NOT generate
    free-form captions.  Instead it returns cosine-similarity scores
    between the image and a set of clinical finding strings.

    Usage
    -----
    wrapper = BioViLWrapper()
    result  = wrapper.get_top_findings("chest_xray.jpg")
    # Returns {"top_findings": [...], "caption": "...", "scores": {...}}
    """

    def __init__(self, device: Optional[str] = None):
        self._engine = None
        self._available: Optional[bool] = None
        self._failure_reason: str = ""
        # BioViL-T always runs on CPU-compatible mode; GPU auto-detected inside hi-ml
        self.device = device

    # ── Lazy loading ─────────────────────────────────────────────────────────

    def _ensure_loaded(self) -> bool:
        if self._available is False:
            return False
        if self._engine is not None:
            return True

        try:
            logger.info("Initialising BioViL-T inference engine…")
            # hi-ml-multimodal >= 0.2.x API
            from health_multimodal.image import get_image_inference
            from health_multimodal.image.utils import ImageModelType
            from health_multimodal.text import get_bert_inference
            from health_multimodal.vlp import ImageTextInferenceEngine

            image_inference = get_image_inference(ImageModelType.BIOVIL_T)
            text_inference = get_bert_inference()

            self._engine = ImageTextInferenceEngine(
                image_inference_engine=image_inference,
                text_inference_engine=text_inference,
            )

            self._available = True
            logger.info("BioViL-T loaded successfully!")
            return True

        except ImportError as e:
            msg = (
                f"BioViL-T dependencies not found: {e}. "
                "Run: pip install hi-ml-multimodal"
            )
            logger.error(msg)
            self._failure_reason = msg
            self._available = False
            return False

        except Exception as e:
            msg = f"Failed to load BioViL-T: {e}"
            logger.error(msg)
            logger.error(traceback.format_exc())
            self._failure_reason = msg
            self._available = False
            return False

    def is_available(self) -> bool:
        self._ensure_loaded()
        return bool(self._available)

    # ── Core scoring ─────────────────────────────────────────────────────────

    def score_findings(
        self,
        image: Image.Image,
        findings: Optional[List[str]] = None,
    ) -> Dict[str, float]:
        """
        Return a dict of {finding_text: similarity_score} for every candidate.

        Parameters
        ----------
        image    : PIL RGB image
        findings : list of clinical strings to score; uses DEFAULT_FINDINGS if None
        """
        if not self._ensure_loaded():
            logger.error(f"BioViL-T not available: {self._failure_reason}")
            return {}

        candidates = findings or DEFAULT_FINDINGS
        if image.mode != "RGB":
            image = image.convert("RGB")

        # hi-ml-multimodal's API takes an image *path* (not a PIL image):
        #   get_similarity_score_from_raw_data(image_path: Path, query_text: str)
        # Passing `image=` raised "unexpected keyword argument 'image'" for every finding,
        # so all scores silently became 0.0. Write the image to a temp file once and reuse it.
        import os
        import tempfile
        from pathlib import Path

        scores: Dict[str, float] = {}
        fd, tmp_name = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            image.save(tmp_path)
            for finding in candidates:
                try:
                    score = self._engine.get_similarity_score_from_raw_data(  # type: ignore[union-attr]
                        image_path=tmp_path,
                        query_text=finding,
                    )
                    scores[finding] = round(float(score), 4)
                except Exception as e:
                    logger.warning(f"Could not score finding '{finding}': {e}")
                    scores[finding] = 0.0
        finally:
            try:
                tmp_path.unlink()
            except OSError:
                pass

        return scores

    # ── High-level API ───────────────────────────────────────────────────────

    def get_top_findings(
        self,
        image: Image.Image,
        findings: Optional[List[str]] = None,
        top_k: int = 3,
    ) -> Dict:
        """
        Return the top-k clinical findings for an image.

        Returns
        -------
        {
          "top_findings": [("finding text", score), ...],   # top_k items
          "scores":       {"finding text": score, ...},     # all candidates
          "caption":      "Chest X-ray showing: ..."        # human-readable summary
        }
        """
        if not self._ensure_loaded():
            return {
                "top_findings": [],
                "scores": {},
                "caption": f"[BioViL-T not available: {self._failure_reason}]",
            }

        all_scores = self.score_findings(image, findings)
        if not all_scores:
            return {
                "top_findings": [],
                "scores": {},
                "caption": "[BioViL-T returned no scores]",
            }

        top = sorted(all_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        # Fix: format float with 3 decimals and cast properly
        caption = "Chest X-ray showing: " + "; ".join(
            f"{k} (score: {float(v):.3f})" for k, v in top
        )

        return {
            "top_findings": top,
            "scores": all_scores,
            "caption": caption,
        }

    # ── Compatibility shim so ModelSelector can call generate_caption ────────

    def generate_caption(
        self,
        image: Image.Image,
        prompt: Optional[str] = None,
        **kwargs,
    ) -> str:
        """
        Compatibility shim: returns the BioViL-T top-findings summary as a string.
        For a full combined report use blip2.generate_medical_report().
        """
        result = self.get_top_findings(image)
        return result.get("caption", "[BioViL-T: no output]")

    def answer_question(
        self,
        image: Image.Image,
        question: str,
        **kwargs,
    ) -> str:
        """
        Limited VQA shim: re-scores all findings and surfaces the top result
        together with a note that this is a similarity score, not a free-form answer.
        """
        result = self.get_top_findings(image)
        top = result.get("top_findings", [])
        if not top:
            return "[BioViL-T: unable to answer]"
        top_finding, top_score = top[0]
        return (
            f"Most likely finding: {top_finding} (similarity: {top_score}). "
            f"Full summary — {result['caption']}"
        )
