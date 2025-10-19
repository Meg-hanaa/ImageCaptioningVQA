# CLIPScore-based reranker with abstention using Hugging Face CLIP

from typing import List, Dict
import torch
import torch.nn.functional as F


class CLIPReRanker:
    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", abstention_threshold: float = 0.15, device: str = "cpu"):
        self.model_name = model_name
        self.abstention_threshold = abstention_threshold
        self.device = device
        self._loaded = False
        self._image_cache: Dict[str, torch.Tensor] = {}

    def _ensure(self):
        if self._loaded:
            return
        try:
            from transformers import CLIPModel, CLIPProcessor
            self._processor = CLIPProcessor.from_pretrained(self.model_name)
            self._model = CLIPModel.from_pretrained(self.model_name)
            self._model.to(self.device)
            self._model.eval()
            self._loaded = True
        except Exception:
            self._loaded = False

    def image_embedding(self, pil_image):
        self._ensure()
        if not self._loaded:
            return None
        # Try cache key from PIL image info if available
        cache_key = None
        try:
            if hasattr(pil_image, "filename") and pil_image.filename:
                cache_key = f"path::{pil_image.filename}"
        except Exception:
            cache_key = None

        if cache_key and cache_key in self._image_cache:
            return self._image_cache[cache_key]

        with torch.no_grad():
            inputs = self._processor(images=pil_image, return_tensors="pt").to(self._model.device)
            image_embeds = self._model.get_image_features(**inputs)
            image_embeds = F.normalize(image_embeds, dim=-1)

        if cache_key:
            self._image_cache[cache_key] = image_embeds
        return image_embeds

    def text_scores(self, image_embeds, texts: List[str]) -> List[float]:
        self._ensure()
        if not self._loaded or image_embeds is None or len(texts) == 0:
            return [len(t) / 100.0 for t in texts]
        with torch.no_grad():
            # Truncate to max 77 tokens for CLIP
            inputs = self._processor(text=texts, padding=True, truncation=True, max_length=77, return_tensors="pt").to(self._model.device)
            text_embeds = self._model.get_text_features(**inputs)
            text_embeds = F.normalize(text_embeds, dim=-1)
            sims = (image_embeds @ text_embeds.T).squeeze(0).tolist()
        return sims

    def select(self, texts: List[str], scores: List[float]) -> str:
        if not texts:
            return "Insufficient visual evidence."
        best_idx = max(range(len(texts)), key=lambda i: scores[i])
        return texts[best_idx] if scores[best_idx] >= self.abstention_threshold else "Insufficient visual evidence."
