# Smart model selector with real model loading

from typing import Optional, Dict, Any
from PIL import Image
import warnings
warnings.filterwarnings("ignore")
from .caption_enhancer import caption_enhancer


class ModelSelector:
    def __init__(self):
        self.models = {}
        self.current_model = "blip2"
        self._initialize_models()

    def _initialize_models(self):
        """Initialize available models registry (lazy loading)"""
        # Always available: Simple analyzer (loaded immediately as it's lightweight)
        from .simple_analyzer import SimpleImageAnalyzer
        self.models["simple"] = SimpleImageAnalyzer()
        print("✅ Simple Analyzer ready")
        
        # Other models will be loaded on first use (lazy loading)
        # This makes startup instant instead of waiting 30+ minutes
        print("📦 Other models will load on first use (lazy loading enabled)")

    def _ensure_model_loaded(self, model_name: str):
        """Lazy load a model if not already loaded"""
        if model_name in self.models:
            return True
            
        print(f"📥 Loading {model_name} model (first time, may take a few minutes)...")
        
        if model_name == "blip2":
            try:
                from .blip2 import BLIP2Wrapper
                self.models["blip2"] = BLIP2Wrapper()
                print("✅ BLIP-2 loaded successfully")
                return True
            except Exception as e:
                print(f"⚠️ BLIP-2 not available: {e}")
                return False
                
        elif model_name == "clip":
            try:
                from .clip import CLIPWrapper
                self.models["clip"] = CLIPWrapper()
                print("✅ CLIP loaded successfully")
                return True
            except Exception as e:
                print(f"❌ Failed to load CLIP: {e}")
                return False
                
        elif model_name == "llava":
            try:
                from .llava import LLaVAWrapper
                self.models["llava"] = LLaVAWrapper()
                print("✅ LLaVA loaded successfully")
                return True
            except Exception as e:
                print(f"⚠️ LLaVA not available: {e}")
                return False
        
        return False
    
    def set_model(self, model_name: str):
        """Set the active model (loads on demand if needed)"""
        # Try to load the model if not already loaded
        if model_name != "simple" and not self._ensure_model_loaded(model_name):
            print(f"⚠️ Model {model_name} failed to load, using simple")
            self.current_model = "simple"
        else:
            self.current_model = model_name
            print(f"🔄 Switched to {model_name} model")

    def get_available_models(self) -> list:
        """Get list of available models (including those not yet loaded)"""
        # Return all models that can be loaded, not just currently loaded ones
        return ["simple", "blip2", "clip", "llava"]

    def generate_caption(
        self,
        image: Image.Image,
        model_name: Optional[str] = None,
        **gen_kwargs,
    ) -> str:
        """Generate caption using specified or current model"""
        model = model_name or self.current_model
        
        # Ensure model is loaded (lazy loading)
        if model != "simple":
            self._ensure_model_loaded(model)

        if model in self.models and hasattr(self.models[model], 'generate_caption'):
            try:
                if model == 'clip':
                    # CLIP generate_caption does not take decoding kwargs
                    raw = self.models[model].generate_caption(image)
                    return caption_enhancer.enhance_caption(raw)
                raw = self.models[model].generate_caption(image, **gen_kwargs)
                return caption_enhancer.enhance_caption(raw)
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
            "llava": {
                "description": "Large Language and Vision Assistant for complex visual reasoning tasks.",
                "version": "1.0",
                "features": [
                    "Advanced visual reasoning",
                    "Detailed image understanding",
                    "Supports complex queries",
                    "Requires significant GPU resources"
                ]
            }
        }
        
        info = {}
        for name, model in self.models.items():
            info[name] = model_descriptions.get(name, {"description": "No description available", "version": "1.0"})
        return info
