import torch
from PIL import Image
import logging
import traceback
from .gpu_utils import get_device, is_gpu_available, clear_gpu_cache, get_memory_info

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LLaVAWrapper:
    def __init__(self, model_path: str = None, device: str = None):
        self.model = None
        self.processor = None
        self.available = None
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
            # Get device map configuration
            device_map = "auto" if self.gpu_available else None
            
            # Use appropriate dtype based on device
            dtype = torch.float16 if self.gpu_available else torch.float32
            
            logger.info(f"Loading LLaVA with device_map={device_map}, dtype={dtype}")
            
            self.model = LlavaForConditionalGeneration.from_pretrained(
                model_id,
                torch_dtype=dtype,
                low_cpu_mem_usage=True,
                device_map=device_map
            )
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
        prompt: str = None,
        max_new_tokens: int = 100,
        num_beams: int = 3,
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
        max_new_tokens: int = 100,
        num_beams: int = 3,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> str:
        if not self._ensure_loaded():
            return "[LLaVA model not available - please check console for errors]"
        
        try:
            prompt = f"USER: <image>\n{question} ASSISTANT:"
            
            inputs = self.processor(text=prompt, images=image, return_tensors="pt")
            
            # Move inputs to the correct device
            if self.gpu_available:
                inputs = {k: v.to(self.device) for k, v in inputs.items()}

            logger.info("Answering question with LLaVA...")
            gen_kwargs = {
                "max_new_tokens": max_new_tokens,
            }
            # Beams vs sampling: allow both; if temperature/top_p provided, enable sampling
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
                generate_ids = self.model.generate(**inputs, **gen_kwargs)
            
            decoded = self.processor.batch_decode(
                generate_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False
            )[0]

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
