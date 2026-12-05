# Smart model selector with real model loading

from typing import Optional, Dict, Any
from PIL import Image
import warnings
warnings.filterwarnings("ignore")
from .caption_enhancer import caption_enhancer


class ModelSelector:
    def __init__(self):
        self.models = {}
        self.load_errors: Dict[str, str] = {}  # model_name -> why it could not be loaded
        self.current_model = "moondream"  # Changed from "blip2" to "moondream" for CPU compatibility
        self._initialize_models()

    def _initialize_models(self):
        """Initialize available models registry (lazy loading)"""
        # Always available: Simple analyzer (loaded immediately as it's lightweight)
        from .simple_analyzer import SimpleImageAnalyzer
        self.models["simple"] = SimpleImageAnalyzer()
        print("[OK] Simple Analyzer ready")
        
        # Other models will be loaded on first use (lazy loading)
        # This makes startup instant instead of waiting 30+ minutes
        print("[INFO] Other models will load on first use (lazy loading enabled)")

    def _ensure_model_loaded(self, model_name: str):
        """Lazy load a model if not already loaded"""
        if model_name in self.models:
            return True
            
        print(f"[LOADING] Loading {model_name} model (first time, may take a few minutes)...")
        
        if model_name == "blip2":
            try:
                from .blip2 import BLIP2Wrapper
                wrapper = BLIP2Wrapper()
                # BLIP2Wrapper loads lazily: force the load now so a failure is detected here
                # instead of every caption silently becoming "[BLIP-2 model not available ...]".
                if not wrapper.is_available():
                    reason = getattr(wrapper, "_failure_reason", "") or "see console output above"
                    raise RuntimeError(reason)
                self.models["blip2"] = wrapper
                print("[OK] BLIP-2 loaded successfully")
                return True
            except Exception as e:
                self.load_errors["blip2"] = str(e)
                print(f"[WARN] BLIP-2 not available: {e}")
                return False

        elif model_name == "llava_med":
            # Previously missing: "llava_med" silently fell back to the "simple" analyzer.
            try:
                from .llava_med import LLaVAMedWrapper
                wrapper = LLaVAMedWrapper()
                if not wrapper.is_available():
                    reason = getattr(wrapper, "_failure_reason", "") or "see console output above"
                    raise RuntimeError(reason)
                self.models["llava_med"] = wrapper
                print(f"[OK] LLaVA-Med loaded successfully ({wrapper.loaded_model_id})")
                return True
            except Exception as e:
                self.load_errors["llava_med"] = str(e)
                print(f"[WARN] LLaVA-Med not available: {e}")
                return False
                
        elif model_name == "clip":
            try:
                from .clip import CLIPWrapper
                self.models["clip"] = CLIPWrapper()
                print("[OK] CLIP loaded successfully")
                return True
            except Exception as e:
                self.load_errors["clip"] = str(e)
                print(f"[ERROR] Failed to load CLIP: {e}")
                return False
                
        elif model_name == "moondream":
            try:
                from .moondream import MoondreamWrapper
                self.models["moondream"] = MoondreamWrapper()
                print("[OK] Moondream2 loaded successfully")
                return True
            except Exception as e:
                self.load_errors["moondream"] = str(e)
                print(f"[WARN] Moondream2 not available: {e}")
                return False

        elif model_name == "biovil":
            try:
                from .biovil import BioViLWrapper
                wrapper = BioViLWrapper()
                if not wrapper.is_available():
                    raise RuntimeError(getattr(wrapper, "_failure_reason", "") or "see console output above")
                self.models["biovil"] = wrapper
                print("[OK] BioViL-T loaded successfully")
                return True
            except Exception as e:
                self.load_errors["biovil"] = str(e)
                print(f"[WARN] BioViL-T not available: {e}")
                return False

        self.load_errors[model_name] = f"Unknown model name '{model_name}'. Available: {self.get_available_models()}"
        print(f"[WARN] {self.load_errors[model_name]}")
        return False
    
    def set_model(self, model_name: str, strict: bool = False):
        """Set the active model (loads on demand if needed).

        strict=True raises RuntimeError instead of silently falling back to the
        "simple" analyzer. Evaluation scripts must use strict=True, otherwise a model
        that failed to load gets scored on placeholder text.
        """
        # Try to load the model if not already loaded
        if model_name != "simple" and not self._ensure_model_loaded(model_name):
            if strict:
                raise RuntimeError(
                    f"Model '{model_name}' could not be loaded: "
                    f"{self.load_errors.get(model_name, 'unknown error')}"
                )
            print(f"[WARN] Model {model_name} failed to load, using simple")
            self.current_model = "simple"
        else:
            self.current_model = model_name
            print(f"[SWITCH] Switched to {model_name} model")

    def get_available_models(self) -> list:
        """Get list of available models (including those not yet loaded)"""
        # Return all models that can be loaded, not just currently loaded ones
        return ["simple", "blip2", "clip", "biovil", "moondream", "llava_med"]

    def generate_caption(
        self,
        image: Image.Image,
        model_name: Optional[str] = None,
        enhance: bool = True,
        medical: bool = False,
        **gen_kwargs,
    ) -> str:
        """Generate caption using specified or current model.

        enhance=False returns the model's raw output. Use it for evaluation:
        caption_enhancer inserts words such as "Additionally," which changes BLEU/CIDEr.
        medical=True makes CLIP rank chest X-ray report sentences instead of
        general-purpose scene phrases.
        """
        model = model_name or self.current_model
        _post = caption_enhancer.enhance_caption if enhance else (lambda c: c)
        
        # Ensure model is loaded (lazy loading)
        if model != "simple":
            self._ensure_model_loaded(model)

        if model in self.models and hasattr(self.models[model], 'generate_caption'):
            try:
                if model == 'clip':
                    # CLIP generate_caption does not take decoding kwargs
                    if medical and hasattr(self.models[model], 'generate_medical_caption'):
                        raw = self.models[model].generate_medical_caption(image)
                    else:
                        raw = self.models[model].generate_caption(image)
                    return _post(raw)
                raw = self.models[model].generate_caption(image, **gen_kwargs)
                return _post(raw)
            except Exception as e:
                print(f"Error with {model} generating caption: {e}, falling back to simple")
                if 'simple' in self.models:
                    try:
                        raw = self.models["simple"].generate_caption(image, **gen_kwargs)
                        return caption_enhancer.enhance_caption(raw)
                    except TypeError:
                        raw = self.models["simple"].generate_caption(image)
                        return caption_enhancer.enhance_caption(raw)
                raise
        else:
            if 'simple' in self.models:
                try:
                    raw = self.models["simple"].generate_caption(image, **gen_kwargs)
                    return caption_enhancer.enhance_caption(raw)
                except TypeError:
                    raw = self.models["simple"].generate_caption(image)
                    return caption_enhancer.enhance_caption(raw)
            return "[No suitable model available]"

    def answer_question(
        self,
        image: Image.Image,
        question: str,
        model_name: Optional[str] = None,
        **gen_kwargs,
    ) -> str:
        """Answer question using specified or current model"""
        model = model_name or self.current_model
        
        # Ensure model is loaded (lazy loading)
        if model != "simple":
            self._ensure_model_loaded(model)

        if model in self.models and hasattr(self.models[model], 'answer_question'):
            try:
                if model == 'clip':
                    # CLIP answer_question does not take decoding kwargs
                    return self.models[model].answer_question(image, question)
                return self.models[model].answer_question(image, question, **gen_kwargs)
            except Exception as e:
                print(f"Error with {model} answering question: {e}, falling back to simple")
                if 'simple' in self.models:
                    try:
                        return self.models["simple"].answer_question(image, question, **gen_kwargs)
                    except TypeError:
                        return self.models["simple"].answer_question(image, question)
                raise
        else:
            if 'simple' in self.models:
                try:
                    return self.models["simple"].answer_question(image, question, **gen_kwargs)
                except TypeError:
                    return self.models["simple"].answer_question(image, question)
            return "[No suitable model available for QA]"

    def get_model_info(self) -> Dict[str, Any]:
        """Get information about available models"""
        model_descriptions = {
            "simple": {
                "description": "A lightweight, offline model that provides basic image analysis. Best for quick previews and testing.",
                "version": "1.0",
                "features": [
                    "Works without internet",
                    "Instant results",
                    "Basic image statistics",
                    "No AI processing"
                ]
            },
            "blip2": {
                "description": "A powerful vision-language model for detailed image understanding.",
                "version": "1.0",
                "features": [
                    "Advanced image captioning",
                    "Contextual question answering",
                    "High accuracy",
                    "Requires GPU for best performance"
                ]
            },
            "clip": {
                "description": "Contrastive Language-Image Pretraining model for image-text understanding.",
                "version": "1.0",
                "features": [
                    "Strong zero-shot capabilities",
                    "Good for image classification",
                    "Fast inference",
                    "Works well for general vision tasks"
                ]
            },
            "moondream": {
                "description": "Moondream2 — fast 1.8B vision-language model. Runs smoothly on CPU.",
                "version": "2.0",
                "features": [
                    "Fast CPU inference (~1.5–3 GB RAM)",
                    "High-quality captioning",
                    "Visual question answering",
                    "No GPU required"
                ]
            },
            "biovil": {
                "description": "Microsoft BioViL-T — chest X-ray grounding & similarity model. Scores clinical findings against the image.",
                "version": "1.0",
                "features": [
                    "Purpose-built for chest radiology",
                    "Image-text similarity scoring",
                    "Clinical finding grounding",
                    "Works best paired with BLIP-2 for full reports"
                ]
            },
        }
        
        info = {}
        for name, model in self.models.items():
            info[name] = model_descriptions.get(name, {"description": "No description available", "version": "1.0"})
        return info

    def generate_full_report(self, image, **kwargs) -> str:
        """
        Generate a complete clinical radiology report using the two-stage pipeline:
          Stage 1 — BioViL-T scores clinical findings (grounding)
          Stage 2 — Current model writes the detailed report conditioned on those findings

        Falls back to current model with the medical prompt alone if BioViL-T is unavailable.
        """
        # Use current model instead of hardcoded BLIP-2
        current_model_name = self.current_model
        self._ensure_model_loaded(current_model_name)
        current_model = self.models.get(current_model_name)

        if current_model is None:
            return f"[generate_full_report: {current_model_name} not available]"

        # Check if the model supports medical report generation
        if hasattr(current_model, "generate_medical_report"):
            return current_model.generate_medical_report(image, **kwargs)
        else:
            # Fallback: use generate_caption with medical prompt
            # For moondream and other models, use use_medical_prompt=True for better results
            return current_model.generate_caption(
                image, 
                prompt="Describe the clinical findings in this chest X-ray in detail.",
                use_medical_prompt=True,
                **kwargs
            )
