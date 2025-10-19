from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from PIL import Image
import torchvision.transforms as T

class ImageProcessor:
    def __init__(self, image_size: int = 384):
        self.transform = T.Compose([
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def __call__(self, img: Image.Image):
        return self.transform(img.convert('RGB'))

class TextProcessor:
    def __init__(self, tokenizer_name: str = 'bert-base-uncased'):
        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    def encode(self, text: str, max_length: int = 64) -> Dict[str, Any]:
        return self.tokenizer(text, truncation=True, padding='max_length', max_length=max_length, return_tensors='pt')

@dataclass
class Sample:
    image_path: str
    text: Optional[str] = None
    question: Optional[str] = None
    answer: Optional[str] = None
    meta: Optional[Dict[str, Any]] = None
