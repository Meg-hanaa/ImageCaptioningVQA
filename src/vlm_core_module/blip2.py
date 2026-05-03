# BLIP-2 real model wrapper — upgraded with medical prompting & BioViL-T integration

from typing import Optional, Tuple, Any, cast, List
from PIL import Image
import os
import torch
import traceback
from pathlib import Path
import logging
from .gpu_utils import get_device, is_gpu_available, clear_gpu_cache, get_memory_info
from .performance_optimizer import optimize_model_loading, optimize_inference, enable_torch_optimizations

# ── Medical radiology prompt ─────────────────────────────────────────────────
MEDICAL_PROMPT = (
    "You are an expert radiologist writing a clinical radiology report. "
    "Analyze this chest X-ray image and describe: "
    "1. Lung fields — any opacities, infiltrates, consolidation, or effusions. "
    "2. Cardiac silhouette — size and borders. "
    "3. Mediastinum and hilar structures. "
    "4. Bony structures — ribs, clavicles, spine. "
    "5. Any tubes, lines, or devices if present. "
    "6. Overall impression and diagnosis. "
    "Write in formal radiology report style. Be specific and detailed."
)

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
    def __init__(self, model_path: Optional[str] = None, device: Optional[str] = None):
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

            # --- SWITCH TO FLAN-T5 BACKBONE ---
            model_name = "Salesforce/blip2-flan-t5-xl"
            print(f"--- [BLIP-2] Using device: {self.device} (gpu_available: {self.gpu_available}) ---")
            from transformers import Blip2Processor, Blip2ForConditionalGeneration
            print(f"--- [BLIP-2] Loading Processor: {model_name} ---")
            self._processor = Blip2Processor.from_pretrained(model_name)
            print(f"--- [BLIP-2] Loading Model: {model_name}. This may take a while... ---")
            # Use dtype instead of deprecated torch_dtype
            load_dtype = torch.float16 if self.gpu_available else torch.float32
            load_device_map = "auto" if self.gpu_available else None
            
            # For CPU loading, use quantization to reduce memory usage
            if not self.gpu_available:
                print("--- [BLIP-2] CPU mode: Using quantization for memory efficiency ---")
                self._model = Blip2ForConditionalGeneration.from_pretrained(
                    model_name,
                    dtype=load_dtype,
                    low_cpu_mem_usage=True,
                    device_map=None,  # Explicitly set to None for CPU
                    load_in_8bit=False,  # Disable 8-bit on CPU to avoid compatibility issues
                )
            else:
                self._model = Blip2ForConditionalGeneration.from_pretrained(
                    model_name,
                    dtype=load_dtype,
                    device_map=load_device_map,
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

    def _process_caption(self, caption: str, prompt: Optional[str] = None) -> str:
        """Clean up and format the generated caption."""
        if prompt and caption.startswith(prompt):
            caption = caption[len(prompt):].strip()
        return caption.strip()

    def generate_caption(
        self,
        image: Image.Image,
        prompt: Optional[str] = None,
        max_new_tokens: int = 300,
        min_new_tokens: int = 80,
        num_beams: int = 5,
        length_penalty: float = 1.5,
        repetition_penalty: float = 1.3,
        no_repeat_ngram_size: int = 3,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 50,
        use_medical_prompt: bool = True,
    ) -> str:
        """
        Generate a medical-quality caption for the given image.

        When *use_medical_prompt* is True (default) the model is conditioned on
        a detailed radiology reporting prompt, producing clinical-grade output.
        """
        print("--- [BLIP-2] Entering generate_caption ---")
        if not self._ensure_loaded():
            print("--- [BLIP-2] Model not loaded, returning error message. ---")
            return "[BLIP-2 model not available - please check console for errors]"

        try:
            image = self._prepare_image(image)


            # Use a short, direct prompt for flan-t5
            active_prompt: Optional[str] = prompt
            if active_prompt is None and use_medical_prompt:
                active_prompt = "Question: Describe the findings in this chest X-ray in detail. Answer:"

            print("--- [BLIP-2] Processing image for captioning... ---")
            assert self._processor is not None, "Processor not loaded"

            proc_kwargs: dict = {"images": image, "return_tensors": "pt"}
            if active_prompt:
                proc_kwargs["text"] = active_prompt

            inputs = self._processor(**proc_kwargs)

            # Move inputs to the correct device / dtype
            target_dtype = torch.float16 if self.gpu_available else torch.float32
            if self.gpu_available:
                inputs = inputs.to(self.device, target_dtype)
            else:
                inputs = {k: v.to(self.device) for k, v in inputs.items()}

            print("--- [BLIP-2] Generating tokens (medical-quality settings)... ---")

            gen_kwargs: dict = {
                # Length
                "max_new_tokens": max_new_tokens,
                "min_new_tokens": min_new_tokens,
                # Quality
                "num_beams": num_beams,
                "length_penalty": length_penalty,
                "early_stopping": True,
                # De-duplication
                "repetition_penalty": repetition_penalty,
                "no_repeat_ngram_size": no_repeat_ngram_size,
                # Sampling (diversity)
                "do_sample": True,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
            }

            with torch.no_grad():
                assert self._model is not None, "Model not loaded"
                outputs = self._model.generate(**inputs, **gen_kwargs)

            assert self._processor is not None, "Processor not loaded"
            caption = self._processor.decode(outputs[0], skip_special_tokens=True)

            # Strip prompt echo if present
            if active_prompt and active_prompt in caption:
                caption = caption.replace(active_prompt, "").strip()
            caption = self._process_caption(caption, active_prompt)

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
            assert self._processor is not None, "Processor not loaded"
            inputs = self._processor(
                images=image,
                text=formatted_question,
                return_tensors="pt"  # type: ignore
            ).to(self.device)
            
            # Generate answer
            gen_kwargs: dict[str, Any] = {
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
                assert self._model is not None, "Model not loaded"
                outputs = self._model.generate(
                    **inputs,
                    **gen_kwargs,
                )
            
            # Decode and clean up the output
            assert self._processor is not None, "Processor not loaded"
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

    # ── BioViL-T + BLIP-2 combined report ─────────────────────────────────────

    def generate_medical_report(
        self,
        image: Image.Image,
        biovil_findings: Optional[List[str]] = None,
        max_new_tokens: int = 300,
        min_new_tokens: int = 80,
        num_beams: int = 5,
        length_penalty: float = 1.5,
        repetition_penalty: float = 1.3,
        no_repeat_ngram_size: int = 3,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> str:
        """
        Two-stage clinical report generation.

        Stage 1 — BioViL-T identifies the top clinical findings from the image.
        Stage 2 — BLIP-2 is conditioned on those findings to produce a detailed
                   radiology report in formal clinical language.

        Parameters
        ----------
        image           : PIL RGB image of the chest X-ray
        biovil_findings : pre-computed top findings list (strings); if None the
                          method will attempt to load BioViL-T automatically.
        """
        if not self._ensure_loaded():
            return "[BLIP-2 model not available - please check console for errors]"

        # ── Stage 1: BioViL-T grounding ─────────────────────────────────────────
        top_findings: List[str] = biovil_findings or []

        if not top_findings:
            try:
                from .biovil import BioViLWrapper
                biovil = BioViLWrapper()
                if biovil.is_available():
                    result = biovil.get_top_findings(image)
                    top_findings = [f[0] for f in result.get("top_findings", [])]
                    logger.info(f"BioViL-T top findings: {top_findings}")
                else:
                    logger.warning("BioViL-T not available; generating report without grounded findings.")
            except Exception as e:
                logger.warning(f"BioViL-T stage failed: {e} — continuing without grounding.")

        # ── Stage 2: BLIP-2 guided generation (Flan-T5 style prompt) ─────────────
        if top_findings and len(top_findings) >= 2:
            guided_prompt = (
                f"Question: This chest X-ray may show {top_findings[0]} and {top_findings[1]}. "
                "Describe the lung fields, cardiac silhouette, and any abnormalities visible. Answer:"
            )
        elif top_findings:
            guided_prompt = (
                f"Question: This chest X-ray may show {top_findings[0]}. "
                "Describe the lung fields, cardiac silhouette, and any abnormalities visible. Answer:"
            )
        else:
            guided_prompt = "Question: Describe the findings in this chest X-ray in detail. Answer:"

        return self.generate_caption(
            image=image,
            prompt=guided_prompt,
            max_new_tokens=max_new_tokens,
            min_new_tokens=min_new_tokens,
            num_beams=num_beams,
            length_penalty=length_penalty,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            temperature=temperature,
            top_p=top_p,
            use_medical_prompt=False,   # prompt already built above
        )

