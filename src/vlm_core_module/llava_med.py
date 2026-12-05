"""
LLaVA-Med Wrapper for Medical Image Captioning
Optimized for 8GB GPU using 4-bit quantization (bitsandbytes)
"""

import torch
from PIL import Image
import logging
import traceback
from typing import Optional, Any, Dict, List
from .gpu_utils import get_device, is_gpu_available, clear_gpu_cache

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Medical-specific prompt templates
MEDICAL_PROMPTS = {
    "caption": (
        "Describe the findings in this medical image. "
        "Include anatomical structures, any abnormalities, and relevant clinical observations."
    ),
    "chest_xray": (
        "Analyze this chest X-ray. Describe the cardiac silhouette, lung fields, "
        "mediastinum, pleural spaces, and any abnormal findings."
    ),
    "report": (
        "Generate a structured radiology report for this image. "
        "Include sections for Findings and Impression."
    ),
    "vqa": "Answer the following medical question about this image: {question}",
}


class LLaVAMedWrapper:
    """
    Wrapper for LLaVA-Med or LLaVA with medical prompt tuning.
    Uses 4-bit quantization to fit within 8GB VRAM.

    Model priority:
    1. microsoft/llava-med-v1.5-mistral-7b (if available)
    2. llava-hf/llava-1.5-7b-hf (fallback with medical prompts)
    """

    # Ordered list of model IDs to try
    MODEL_CANDIDATES = [
        "microsoft/llava-med-v1.5-mistral-7b",
        "llava-hf/llava-v1.5-mistral-7b-hf",
        "llava-hf/llava-1.5-7b-hf",
    ]

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: Optional[str] = None,
        load_in_4bit: bool = True,
    ):
        self.model = None
        self.processor = None
        self.tokenizer = None
        self.available: Optional[bool] = None
        self._failure_reason = ""
        self.device = device or get_device()
        self.gpu_available = is_gpu_available()
        self.load_in_4bit = load_in_4bit and self.gpu_available
        self.model_id: Optional[str] = model_path  # allow override
        self.loaded_model_id: Optional[str] = None

    # ------------------------------------------------------------------
    # Lazy loading
    # ------------------------------------------------------------------
    def _ensure_loaded(self) -> bool:
        if self.available is False:
            return False
        if self.model is not None:
            return True

        try:
            logger.info("Initializing LLaVA-Med model...")
            
            if not self.gpu_available:
                import os
                try:
                    import psutil
                    avail_gb = psutil.virtual_memory().total / (1024 ** 3)
                except ImportError:
                    # Conservative estimate if psutil is not installed
                    avail_gb = 0

                MIN_RAM_GB = 24  # 14 GB model + 10 GB for OS/inference
                if avail_gb < MIN_RAM_GB:
                    ram_msg = f"{avail_gb:.1f}" if avail_gb > 0 else "unknown"
                    msg = (
                        f"LLaVA-Med 7B requires a GPU or ≥{MIN_RAM_GB} GB RAM for CPU inference. "
                        f"Your system has {ram_msg} GB RAM and no GPU. "
                        f"Please use BLIP-2 or CLIP instead — they work well on your hardware."
                    )
                    logger.error(msg)
                    self._failure_reason = msg
                    self.available = False
                    return False

            from transformers import (
                LlavaForConditionalGeneration,
                AutoProcessor,
                BitsAndBytesConfig,
            )

            # Build quantization config for 8 GB GPU
            quant_config = None
            if self.load_in_4bit:
                try:
                    quant_config = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_compute_dtype=torch.float16,
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_quant_type="nf4",
                    )
                    logger.info("4-bit quantization enabled (8 GB GPU mode)")
                except Exception as e:
                    logger.warning(f"BitsAndBytes not available, falling back to fp16: {e}")
                    quant_config = None

            # Try each candidate model until one succeeds
            candidates = [self.model_id] if self.model_id else self.MODEL_CANDIDATES
            last_error = None

            for model_id in candidates:
                try:
                    logger.info(f"Trying model: {model_id}")
                    self.processor = AutoProcessor.from_pretrained(model_id)

                    load_kwargs: Dict[str, Any] = {
                        "low_cpu_mem_usage": True,
                    }

                    if quant_config is not None:
                        load_kwargs["quantization_config"] = quant_config
                        load_kwargs["device_map"] = "auto"
                    elif self.gpu_available:
                        load_kwargs["torch_dtype"] = torch.float16
                        load_kwargs["device_map"] = "auto"

                    self.model = LlavaForConditionalGeneration.from_pretrained(
                        model_id, **load_kwargs
                    )
                    self.model.eval()
                    self.loaded_model_id = model_id
                    self.available = True
                    logger.info(f"LLaVA-Med loaded successfully: {model_id}")
                    return True

                except Exception as e:
                    last_error = e
                    logger.warning(f"Could not load {model_id}: {e}")
                    self.model = None
                    self.processor = None
                    continue

            logger.error(f"All LLaVA-Med candidates failed. Last error: {last_error}")
            self.available = False
            return False

        except ImportError as e:
            logger.error(f"Missing dependencies: {e}")
            logger.error("pip install transformers torch accelerate bitsandbytes")
            self.available = False
            return False
        except Exception as e:
            logger.error(f"Failed to load LLaVA-Med: {e}")
            logger.error(traceback.format_exc())
            self.available = False
            return False

    def is_available(self) -> bool:
        self._ensure_loaded()
        return bool(self.available)

    # ------------------------------------------------------------------
    # Core generation
    # ------------------------------------------------------------------
    def _generate(
        self,
        image: Image.Image,
        text_prompt: str,
        max_new_tokens: int = 256,
        num_beams: int = 3,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> str:
        """Low-level generation shared by all public methods."""
        if not self._ensure_loaded():
            return f"[LLaVA-Med not available: {self._failure_reason or 'check console for errors'}]"

        try:
            if image.mode != "RGB":
                image = image.convert("RGB")

            # Build prompt
            prompt = f"USER: <image>\n{text_prompt} ASSISTANT:"

            assert self.processor is not None
            inputs = self.processor(text=prompt, images=image, return_tensors="pt")

            # Move to device
            if self.gpu_available:
                inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}

            gen_kwargs: Dict[str, Any] = {"max_new_tokens": max_new_tokens}
            if num_beams and num_beams > 1:
                gen_kwargs["num_beams"] = int(num_beams)
                gen_kwargs["early_stopping"] = True
            if temperature is not None or top_p is not None:
                gen_kwargs["do_sample"] = True
                if temperature is not None:
                    gen_kwargs["temperature"] = float(temperature)
                if top_p is not None:
                    gen_kwargs["top_p"] = float(top_p)

            with torch.no_grad():
                assert self.model is not None
                output_ids = self.model.generate(**inputs, **gen_kwargs)

            decoded = self.processor.batch_decode(
                output_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]

            # Extract assistant reply
            marker = "ASSISTANT:"
            if marker in decoded:
                answer = decoded[decoded.rfind(marker) + len(marker) :].strip()
            else:
                answer = decoded.strip()

            return answer

        except Exception as e:
            logger.error(f"Error during LLaVA-Med inference: {e}")
            logger.error(traceback.format_exc())
            return f"[Error during LLaVA-Med inference: {e}]"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def generate_caption(
        self,
        image: Image.Image,
        prompt: Optional[str] = None,
        max_new_tokens: int = 150,
        num_beams: int = 3,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> str:
        """Generate a general or medical caption for an image."""
        text_prompt = prompt or MEDICAL_PROMPTS["caption"]
        return self._generate(
            image, text_prompt,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            temperature=temperature,
            top_p=top_p,
        )

    def generate_medical_report(
        self,
        image: Image.Image,
        modality: str = "chest_xray",
        max_new_tokens: int = 300,
    ) -> str:
        """Generate a structured radiology report."""
        text_prompt = MEDICAL_PROMPTS.get(modality, MEDICAL_PROMPTS["report"])
        return self._generate(image, text_prompt, max_new_tokens=max_new_tokens)

    def answer_question(
        self,
        image: Image.Image,
        question: str,
        max_new_tokens: int = 100,
        num_beams: int = 3,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> str:
        """Answer a medical question about an image."""
        text_prompt = MEDICAL_PROMPTS["vqa"].format(question=question)
        return self._generate(
            image, text_prompt,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            temperature=temperature,
            top_p=top_p,
        )

    def generate_batch(
        self,
        images: List[Image.Image],
        prompts: Optional[List[str]] = None,
        max_new_tokens: int = 150,
    ) -> List[str]:
        """Generate captions for a batch of images (sequential for memory safety)."""
        default_prompt = MEDICAL_PROMPTS["caption"]
        results: List[str] = []
        for i, img in enumerate(images):
            prompt = prompts[i] if prompts and i < len(prompts) else default_prompt
            caption = self._generate(img, prompt, max_new_tokens=max_new_tokens)
            results.append(caption)
            # Clear cache between images to avoid OOM on 8 GB GPU
            if self.gpu_available and (i + 1) % 5 == 0:
                clear_gpu_cache()
        return results
