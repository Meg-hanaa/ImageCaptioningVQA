"""
Moondream2 Wrapper for Vision-Language Understanding
Lightweight 1.8B parameter model — runs fast on CPU (~1.5-3 GB RAM)
"""

import torch
import gc
from PIL import Image
import logging
import traceback
from typing import Optional
from .gpu_utils import get_device, is_gpu_available, clear_gpu_cache

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Maximum image dimension to keep memory manageable
_MAX_IMAGE_SIZE = 512


def _resize_for_memory(image: Image.Image, max_size: int = _MAX_IMAGE_SIZE) -> Image.Image:
    """Down-scale image so the longest side is at most *max_size* pixels."""
    w, h = image.size
    if max(w, h) <= max_size:
        return image
    scale = max_size / max(w, h)
    new_w, new_h = int(w * scale), int(h * scale)
    logger.info(f"Resizing input image from {w}×{h} → {new_w}×{new_h} to save memory")
    return image.resize((new_w, new_h), Image.LANCZOS)


class MoondreamWrapper:
    """
    Wrapper for vikhyatk/moondream2 — a 1.8B parameter vision-language model.

    Moondream2 is small enough to run on CPU with ~1.5–3 GB RAM while still
    producing high-quality captions and VQA answers.  It exposes a simple API:
      - model.caption(image)  → captioning
      - model.query(image, question)  → visual question answering
    """

    MODEL_ID = "vikhyatk/moondream2"
    # Pin a specific revision for reproducibility
    MODEL_REVISION = "2025-01-09"

    def __init__(self, model_path: Optional[str] = None, device: Optional[str] = None):
        self.model = None
        self.available: Optional[bool] = None
        self._failure_reason = ""
        self.device = device or get_device()
        self.gpu_available = is_gpu_available()

    def _ensure_loaded(self) -> bool:
        if self.available is False:
            return False
        if self.model is not None:
            return True

        try:
            logger.info("Initializing Moondream2 model...")
            from transformers import AutoModelForCausalLM

            model_id = self.MODEL_ID
            logger.info(f"   Loading model: {model_id}")
            logger.info("   Moondream2 is ~1.8B params (~3.6 GB download). Much faster than 7B models.")

            # Choose dtype based on device
            if self.gpu_available:
                dtype = torch.float16
                device_map = {"": "cuda"}
            else:
                dtype = torch.float32
                device_map = {"": "cpu"}

            logger.info(f"   Loading with dtype={dtype}, device_map={device_map}")

            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                revision=self.MODEL_REVISION,
                trust_remote_code=True,
                device_map=device_map,
                torch_dtype=dtype,
            )
            self.model.eval()

            self.available = True
            logger.info("Moondream2 loaded successfully!")
            return True

        except ImportError as e:
            msg = f"Moondream2 dependencies not found: {e}. pip install transformers torch"
            logger.error(msg)
            self._failure_reason = msg
            self.available = False
            return False
        except Exception as e:
            msg = f"Failed to load Moondream2: {e}"
            logger.error(msg)
            logger.error(traceback.format_exc())
            self._failure_reason = msg
            self.available = False
            return False

    def is_available(self) -> bool:
        self._ensure_loaded()
        return bool(self.available)

    def generate_caption(
        self,
        image: Image.Image,
        prompt: Optional[str] = None,
        max_new_tokens: int = 256,
        num_beams: int = 1,
        temperature: float = 0.7,
        top_p: float = 0.9,
        use_medical_prompt: bool = False,
        **kwargs,
    ) -> str:
        """Generate a caption for the image using Moondream2's built-in captioning."""
        if not self._ensure_loaded():
            return f"[Moondream2 not available: {self._failure_reason or 'check console'}]"

        try:
            if image.mode != "RGB":
                image = image.convert("RGB")
            image = _resize_for_memory(image)

            logger.info("Generating caption with Moondream2...")

            # If use_medical_prompt is True, use the medical prompt for detailed analysis
            if use_medical_prompt:
                medical_prompt = "Describe the clinical findings in this medical image in detail."
                return self.answer_question(image, medical_prompt)

            # If a custom prompt is given and it looks like a question/VQA, use query mode
            if prompt:
                # Check if prompt looks like a VQA question (contains "Question:" or ends with "?")
                if "Question:" in prompt or prompt.strip().endswith("?"):
                    # Extract the actual question if it's in "Question: ... Answer:" format
                    if "Question:" in prompt:
                        # Extract question part, remove "Answer:" suffix if present
                        question = prompt.split("Question:")[1].strip()
                        if "Answer:" in question:
                            question = question.split("Answer:")[0].strip()
                        return self.answer_question(image, question)
                    else:
                        return self.answer_question(image, prompt)
                else:
                    # If prompt doesn't look like a question, use it as a query
                    return self.answer_question(image, prompt)

            with torch.no_grad():
                result = self.model.caption(image, length="normal")

            caption = result.get("caption", "") if isinstance(result, dict) else str(result)
            # Handle generator/streaming response
            if hasattr(caption, '__iter__') and not isinstance(caption, str):
                caption = "".join(caption)

            gc.collect()
            if self.gpu_available:
                clear_gpu_cache()

            logger.info(f"Moondream2 Caption: {caption}")
            return caption.strip()

        except Exception as e:
            logger.error(f"Error during Moondream2 captioning: {e}")
            logger.error(traceback.format_exc())
            return f"[Error during Moondream2 captioning: {e}]"

    def answer_question(
        self,
        image: Image.Image,
        question: str,
        max_new_tokens: int = 256,
        num_beams: int = 1,
        temperature: float = 0.7,
        top_p: float = 0.9,
        **kwargs,
    ) -> str:
        """Answer a question about the image using Moondream2's query API."""
        if not self._ensure_loaded():
            return f"[Moondream2 not available: {self._failure_reason or 'check console'}]"

        try:
            if image.mode != "RGB":
                image = image.convert("RGB")
            image = _resize_for_memory(image)

            logger.info(f"Answering question with Moondream2: {question[:80]}...")

            with torch.no_grad():
                result = self.model.query(image, question)

            answer = result.get("answer", "") if isinstance(result, dict) else str(result)
            # Handle generator/streaming response
            if hasattr(answer, '__iter__') and not isinstance(answer, str):
                answer = "".join(answer)

            gc.collect()
            if self.gpu_available:
                clear_gpu_cache()

            logger.info(f"Moondream2 Answer: {answer}")
            return answer.strip()

        except Exception as e:
            logger.error(f"Error during Moondream2 VQA: {e}")
            logger.error(traceback.format_exc())
            return f"[Error during Moondream2 VQA: {e}]"
