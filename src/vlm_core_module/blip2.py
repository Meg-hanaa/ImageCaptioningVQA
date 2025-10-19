# BLIP-2 real model wrapper (updated to use downloaded model)

from typing import Optional, Tuple
from PIL import Image
import os
import torch
import traceback
from pathlib import Path
import logging
from .gpu_utils import get_device, is_gpu_available, clear_gpu_cache, get_memory_info
from .performance_optimizer import optimize_model_loading, optimize_inference, enable_torch_optimizations

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('blip2.log')
    ]
)
logger = logging.getLogger('blip2')

class BLIP2Wrapper:
    def __init__(self, model_path: str = None, device: str = None):
        self.device = device or get_device()
        self.gpu_available = is_gpu_available()
        self.model_path = model_path or os.path.join(os.path.dirname(__file__), "..", "..", "models", "blip2_model")
        self._model = None
        self._processor = None
        self._available = None

    def _ensure_loaded(self):
        print("--- [BLIP-2] Entering _ensure_loaded ---")
        if self._available is False:
            print("--- [BLIP-2] Model explicitly marked as unavailable. Aborting. ---")
            return False
            
        if self._model is not None and self._processor is not None:
            print("--- [BLIP-2] Model already loaded. Skipping. ---")
            return True
            
        try:
            print("--- [BLIP-2] Attempting to initialize model... ---")
            
            # Check for accelerate
            try:
                import accelerate
                print(f"--- [BLIP-2] accelerate version: {accelerate.__version__} is installed. ---")
            except ImportError:
                print("--- [BLIP-2] 'accelerate' library not found. This is required. Please run: pip install accelerate ---")
                self._available = False
                return False

            model_name = "Salesforce/blip2-opt-2.7b"
            print(f"--- [BLIP-2] Using device: {self.device} (gpu_available: {self.gpu_available}) ---")
            
            from transformers import Blip2Processor, Blip2ForConditionalGeneration
            
            print(f"--- [BLIP-2] Loading Processor: {model_name} ---")
            self._processor = Blip2Processor.from_pretrained(model_name)
            
            print(f"--- [BLIP-2] Loading Model: {model_name}. This may take a while... ---")
            # Choose dtype/device_map based on GPU availability
            load_dtype = torch.float16 if self.gpu_available else torch.float32
            load_device_map = "auto" if self.gpu_available else None
            if load_device_map is not None:
                self._model = Blip2ForConditionalGeneration.from_pretrained(
                    model_name,
                    torch_dtype=load_dtype,
                    device_map=load_device_map,
                    low_cpu_mem_usage=True
                )
            else:
                self._model = Blip2ForConditionalGeneration.from_pretrained(
                    model_name,
                    torch_dtype=load_dtype,
                    low_cpu_mem_usage=True
                )
            
            self._model.eval()
            self._available = True
            print("--- [BLIP-2] Model loaded successfully! ---")
            return True
            
        except Exception as e:
            print(f"--- [BLIP-2] FAILED to load model: {str(e)} ---")
            print(traceback.format_exc())
            self._model = None
            self._processor = None
            self._available = False
            return False

    def is_available(self) -> bool:
        self._ensure_loaded()
        return bool(self._available)

    def _prepare_image(self, image: Image.Image) -> Image.Image:
        """Prepare the image for processing."""
        if image.mode != "RGB":
            image = image.convert("RGB")
        return image

    def _process_caption(self, caption: str, prompt: str = None) -> str:
        """Clean up and format the generated caption."""
        if prompt and caption.startswith(prompt):
            caption = caption[len(prompt):].strip()
        return caption.strip()

    def generate_caption(
        self,
        image: Image.Image,
        prompt: Optional[str] = None,
        max_new_tokens: int = 100,
        num_beams: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
    ) -> str:
        """Generate a caption for the given image."""
        print("--- [BLIP-2] Entering generate_caption ---")
        if not self._ensure_loaded():
            print("--- [BLIP-2] Model not loaded, returning error message. ---")
            return "[BLIP-2 model not available - please check console for errors]"

        try:
            image = self._prepare_image(image)
            # BLIP-2 captioning is unconditional - do not pass text prompt
            # Only use text for VQA (visual question answering)
            
            print("--- [BLIP-2] Processing image for captioning... ---")
            inputs = self._processor(
                images=image,
                return_tensors="pt"
            )
            
            # Move inputs to the correct device
            if self.gpu_available:
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            print("--- [BLIP-2] Generating tokens... ---")
            
            # Apply performance optimizations
            optimizations = optimize_inference("blip2")
            
            gen_kwargs = {
                "max_new_tokens": min(max_new_tokens, optimizations.get("max_new_tokens", max_new_tokens)),
                "num_beams": optimizations.get("num_beams", num_beams or 1),
                "early_stopping": optimizations.get("early_stopping", True),
                "do_sample": optimizations.get("do_sample", False),
            }
            
            # Override with user parameters if provided
            if num_beams is not None:
                gen_kwargs["num_beams"] = int(num_beams)
            if (temperature is not None) or (top_p is not None):
                gen_kwargs["do_sample"] = True
                if temperature is not None:
                    gen_kwargs["temperature"] = float(temperature)
                if top_p is not None:
                    gen_kwargs["top_p"] = float(top_p)

            with torch.no_grad():
                outputs = self._model.generate(
                    **inputs,
                    **gen_kwargs,
                )
            
            caption = self._processor.decode(outputs[0], skip_special_tokens=True)
            caption = self._process_caption(caption)
            
            print(f"--- [BLIP-2] Generated caption: {caption} ---")
            return caption
            
        except Exception as e:
            error_msg = f"Error generating caption: {str(e)}"
            print(f"--- [BLIP-2] {error_msg} ---")
            print(traceback.format_exc())
            return f"[Error: {error_msg}]"

    def answer_question(
        self,
        image: Image.Image,
        question: str,
        max_new_tokens: int = 50,
        num_beams: Optional[int] = 3,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
    ) -> str:
        """Answer a question about the given image."""
        if not self._ensure_loaded():
            return "[BLIP-2 model not available - please check console for errors]"

        try:
            # Prepare the image
            image = self._prepare_image(image)
            
            logger.info(f"Answering question: {question}")
            
            # BLIP-2 VQA: Use a prompt that encourages short answers
            # Format: "Question: {question} Short answer:"
            formatted_question = f"Question: {question.strip()} Short answer:"
            logger.info(f"Formatted prompt: '{formatted_question}'")
            
            # Process the image and question
            inputs = self._processor(
                images=image,
                text=formatted_question,
                return_tensors="pt"
            ).to(self.device)
            
            # Generate answer
            gen_kwargs = {
                "max_new_tokens": max_new_tokens,
                "no_repeat_ngram_size": 2,
            }
            if num_beams is not None:
                gen_kwargs["num_beams"] = int(num_beams)
                gen_kwargs["early_stopping"] = True
            if (temperature is not None) or (top_p is not None):
                gen_kwargs["do_sample"] = True
                if temperature is not None:
                    gen_kwargs["temperature"] = float(temperature)
                if top_p is not None:
                    gen_kwargs["top_p"] = float(top_p)

            with torch.no_grad():
                outputs = self._model.generate(
                    **inputs,
                    **gen_kwargs,
                )
            
            # Decode and clean up the output
            answer = self._processor.decode(outputs[0], skip_special_tokens=True)
            logger.info(f"Raw answer from model: '{answer}'")
            
            # Remove the prompt if it's echoed in the answer
            if formatted_question.lower() in answer.lower():
                # Find where the prompt ends and answer begins
                idx = answer.lower().find(formatted_question.lower())
                if idx != -1:
                    answer = answer[idx + len(formatted_question):].strip()
                    logger.info(f"After removing prompt: '{answer}'")
            
            # Clean up common artifacts
            answer = answer.strip()
            
            # Remove common prefixes
            for prefix in ["answer:", "a:", "the answer is", "it is"]:
                if answer.lower().startswith(prefix):
                    answer = answer[len(prefix):].strip()
                    break
            
            # Handle empty answer
            if not answer or len(answer.strip()) == 0:
                logger.warning("Empty answer after cleaning, returning raw output")
                answer = self._processor.decode(outputs[0], skip_special_tokens=True)
                if not answer or len(answer.strip()) == 0:
                    return "[Model generated empty response]"
            
            # Capitalize first letter
            if answer and len(answer) > 0:
                answer = answer[0].upper() + answer[1:] if len(answer) > 1 else answer.upper()
            
            logger.info(f"Final answer: '{answer}'")
            return answer
            
        except Exception as e:
            error_msg = f"Error answering question: {str(e)}"
            logger.error(error_msg)
            logger.error(traceback.format_exc())
            return f"[Error: {error_msg}]"

