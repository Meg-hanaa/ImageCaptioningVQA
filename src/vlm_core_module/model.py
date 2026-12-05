# VLM core model wrapper with multi-model support

from typing import Optional
from PIL import Image
from .model_selector import ModelSelector
from ..hallucination_mitigation_module.advanced_mitigator import (
    AdvancedHallucinationMitigator,
)
from .. import get_config as _get_config
from .caption_enhancer import caption_enhancer


class VLMModel:
    def __init__(self, model_name: str = "simple", device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self._model_selector = ModelSelector()
        # Don't load model at init - let lazy loading handle it
        # self._model_selector.set_model(model_name)
        # Load configuration and mitigation components
        self._cfg = _get_config()
        mitigation_enabled = self._cfg.get("mitigation", {}).get("enabled", True)
        abstention_threshold = (
            self._cfg.get("mitigation", {}).get("abstention_threshold", 0.15)
        )
        # Temporarily disable hallucination mitigation for faster startup
        # TODO: Re-enable with lazy loading and fix CLIP token length issue
        self._mitigator: Optional[AdvancedHallucinationMitigator] = None
        self._mitigator: Optional[AdvancedHallucinationMitigator] = (
            AdvancedHallucinationMitigator(
                clip_model=self._cfg.get("clip", {}).get(
                     "model_name", "openai/clip-vit-base-patch32"
                ),
                device=self.device,
                abstention_threshold=abstention_threshold,
                knowledge_base_path=self._cfg.get("knowledge", {}).get("path"),
            )
        if mitigation_enabled
        else None
        )

    def generate_caption(
        self,
        image: Image.Image,
        context: Optional[str] = None,
        max_new_tokens: int = 100,
        num_beams: int = 1,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> str:
        text = self._model_selector.generate_caption(
            image,
            self.model_name,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            temperature=temperature,
            top_p=top_p,
        )
        # Hallucination mitigation and abstention
        if self._mitigator and isinstance(text, str):
            score = self._mitigator.comprehensive_hallucination_check(
                image,
                text,
                context_info={"dataset": (context or "")},
            )
            if getattr(score, "should_abstain", False):
                return "Insufficient visual evidence."
        
        # Enhance caption quality
        if isinstance(text, str) and text.strip():
            text = caption_enhancer.enhance_caption(text)
        
        return text

    def answer_question(
        self,
        image: Image.Image,
        question: str,
        context: Optional[str] = None,
        max_new_tokens: int = 100,
        num_beams: int = 1,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> str:
        answer = self._model_selector.answer_question(
            image,
            question,
            self.model_name,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            temperature=temperature,
            top_p=top_p,
        )
        # Hallucination mitigation and abstention
        if self._mitigator and isinstance(answer, str):
            score = self._mitigator.comprehensive_hallucination_check(
                image,
                answer,
                context_info={"dataset": (context or ""), "question": question},
            )
            if getattr(score, "should_abstain", False):
                return "Insufficient visual evidence."
        
        # Enhance answer quality
        if isinstance(answer, str) and answer.strip():
            answer = caption_enhancer.enhance_caption(answer)
        
        return answer
    
    def set_model(self, model_name: str):
        """Switch to a different model"""
        self.model_name = model_name
        self._model_selector.set_model(model_name)
    
    def get_available_models(self) -> list:
        """Get list of available models"""
        return self._model_selector.get_available_models()
    
    def get_model_info(self) -> dict:
        """Get information about available models"""
        return self._model_selector.get_model_info()

    def generate_full_report(self, image, **kwargs) -> str:
        """
        Two-stage clinical radiology report:
          1. BioViL-T identifies the most likely chest findings
          2. BLIP-2 writes a formal report conditioned on those findings
        Falls back to BLIP-2 with the medical prompt if BioViL-T is unavailable.
        """
        return self._model_selector.generate_full_report(image, **kwargs)
