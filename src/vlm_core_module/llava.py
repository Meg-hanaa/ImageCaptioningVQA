import torch
import gc
from PIL import Image
import logging
import traceback
from typing import Optional, Any
from .gpu_utils import get_device, is_gpu_available, clear_gpu_cache, get_memory_info

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Maximum image dimension to keep memory manageable on CPU
_MAX_IMAGE_SIZE = 336  # LLaVA 1.5 native CLIP-ViT resolution


def _resize_for_memory(image: Image.Image, max_size: int = _MAX_IMAGE_SIZE) -> Image.Image:
    """Down-scale image so the longest side is at most *max_size* pixels.

    LLaVA 1.5 uses a 336×336 CLIP-ViT encoder, so feeding larger images just
    wastes RAM on the pre-processing side without any quality benefit.
    """
    w, h = image.size
    if max(w, h) <= max_size:
        return image
    scale = max_size / max(w, h)
    new_w, new_h = int(w * scale), int(h * scale)
    logger.info(f"Resizing input image from {w}×{h} → {new_w}×{new_h} to save memory")
    return image.resize((new_w, new_h), Image.LANCZOS)


class LLaVAWrapper:
    def __init__(self, model_path: Optional[str] = None, device: Optional[str] = None):
        self.model = None
        self.processor = None
        self.available = None
        self._failure_reason = ""
        self.device = device or get_device()
        self.gpu_available = is_gpu_available()

    def _ensure_loaded(self):
        if self.available is False:
            return False
        if self.model is not None:
            return True

        try:
            logger.info("Initializing LLaVA model via transformers...")
            from transformers import LlavaForConditionalGeneration, AutoProcessor

            model_id = "llava-hf/llava-1.5-7b-hf"
            logger.info(f"   Loading model: {model_id}")
            logger.info("   This is a large download (~13 GB) and may take a long time.")

            self.processor = AutoProcessor.from_pretrained(model_id)

            if self.gpu_available:
                # ── GPU path: use BnB 4-bit quantization ──
                from transformers import BitsAndBytesConfig
                logger.info("Loading LLaVA with 4-bit GPU quantization...")
                self.model = LlavaForConditionalGeneration.from_pretrained(
                    model_id,
                    low_cpu_mem_usage=True,
                    device_map="auto",
                    torch_dtype=torch.float16,
                    quantization_config=BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_compute_dtype=torch.float16,
                    ),
                )
            else:
                # ── CPU path: LLaVA 7B needs ~14 GB bf16 + inference RAM ──
                # On CPU-only systems with < 24 GB RAM, loading the model
                # leaves almost no headroom for inference, causing OOM crashes
                # that kill the entire Gradio server.  Fail fast with a clear
                # message instead of crashing.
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
                        f"LLaVA 7B requires a GPU or ≥{MIN_RAM_GB} GB RAM for CPU inference. "
                        f"Your system has {ram_msg} GB RAM and no GPU. "
                        f"Please use BLIP-2 or CLIP instead — they work well on your hardware."
                    )
                    logger.error(msg)
                    self._failure_reason = msg
                    self.available = False
                    return False

            # Set evaluation mode
            self.model.eval()

            self.available = True
            logger.info("LLaVA model loaded successfully!")
            return True

        except ImportError:
            logger.error("LLaVA dependencies not found. Please install them:")
            logger.error("   pip install transformers torch accelerate")
            self.available = False
            return False
        except Exception as e:
            logger.error(f"Failed to load LLaVA model: {e}")
            logger.error(traceback.format_exc())
            self.available = False
            return False

    def is_available(self) -> bool:
        self._ensure_loaded()
        return bool(self.available)

    def generate_caption(
        self,
        image: Image.Image,
        prompt: Optional[str] = None,
        max_new_tokens: int = 50,
        num_beams: int = 1,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> str:
        """Generates a caption for the image using a default question."""
        question = prompt or "Provide a detailed and accurate description of this image, including the main objects, setting, colors, and any notable features."
        return self.answer_question(
            image,
            question,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            temperature=temperature,
            top_p=top_p,
        )

    def answer_question(
        self,
        image: Image.Image,
        question: str,
        max_new_tokens: int = 50,
        num_beams: int = 1,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> str:
        if not self._ensure_loaded():
            return f"[LLaVA not available: {self._failure_reason or 'check console for errors'}]"
        
        try:
            # ── Resize image to LLaVA's native 336px to avoid wasting RAM ──
            image = _resize_for_memory(image)

            prompt = f"USER: <image>\n{question} ASSISTANT:"
            
            assert self.processor is not None, "Processor not loaded"
            inputs = self.processor(text=prompt, images=image, return_tensors="pt")  # type: ignore
            
            # Move inputs to the correct device
            if self.gpu_available:
                inputs = {k: v.to(self.device) for k, v in inputs.items()}

            logger.info("Answering question with LLaVA...")

            # ── Build generation kwargs ──────────────────────────────────
            # On CPU with 4-bit quantization, beam search multiplies memory
            # usage by num_beams (each beam keeps its own KV-cache copy).
            # Default to greedy decoding (num_beams=1, no sampling) which
            # uses the absolute minimum memory.
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
            }

            effective_beams = int(num_beams) if num_beams is not None else 1
            if effective_beams > 1 and not self.gpu_available:
                logger.info(
                    f"Overriding num_beams={effective_beams} → 1 (CPU memory-safe greedy decoding)"
                )
                effective_beams = 1

            if effective_beams > 1:
                gen_kwargs["num_beams"] = effective_beams
                gen_kwargs["early_stopping"] = True
            else:
                gen_kwargs["num_beams"] = 1
                # Use greedy decoding on CPU – no sampling overhead
                if not self.gpu_available:
                    gen_kwargs["do_sample"] = False
                elif (temperature is not None) or (top_p is not None):
                    gen_kwargs["do_sample"] = True
                    if temperature is not None:
                        gen_kwargs["temperature"] = float(temperature)
                    if top_p is not None:
                        gen_kwargs["top_p"] = float(top_p)

            with torch.no_grad():
                assert self.model is not None, "Model not loaded"
                generate_ids = self.model.generate(**inputs, **gen_kwargs)

            # ── Free intermediate tensors immediately ────────────────────
            del inputs
            gc.collect()
            if self.gpu_available:
                clear_gpu_cache()
            
            assert self.processor is not None, "Processor not loaded"
            decoded = self.processor.batch_decode(
                generate_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False
            )[0]

            del generate_ids
            gc.collect()

            # Extract only the assistant's reply following the last 'ASSISTANT:' marker
            assistant_marker = "ASSISTANT:"
            if assistant_marker in decoded:
                last_pos = decoded.rfind(assistant_marker)
                answer = decoded[last_pos + len(assistant_marker):].strip()
            else:
                # Fallback: try to remove anything up to the first newline after a 'USER:' block
                if "USER:" in decoded:
                    # Take text after the first newline following the USER block
                    split_idx = decoded.find("\n", decoded.find("USER:"))
                    answer = decoded[split_idx + 1:].strip() if split_idx != -1 else decoded.strip()
                else:
                    answer = decoded.strip()

            logger.info(f"LLaVA Answer: {answer}")
            return answer

        except Exception as e:
            logger.error(f"Error during LLaVA inference: {e}")
            logger.error(traceback.format_exc())
            return f"[Error during LLaVA inference: {e}]"
