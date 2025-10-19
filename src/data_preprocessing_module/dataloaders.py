# Dataloader utilities for captioning and VQA

from typing import Any, Dict, List, Optional
from pathlib import Path
from PIL import Image
from torch.utils.data import DataLoader

from .processors import ImageProcessor, Sample


def default_collate(samples: List[Sample], image_processor: Optional[ImageProcessor] = None) -> Dict[str, Any]:
    image_processor = image_processor or ImageProcessor()
    batch_images = []
    texts = []
    questions = []
    answers = []
    metas: List[Dict[str, Any]] = []
    for s in samples:
        img_path = Path(s.image_path) if s.image_path else None
        try:
            if img_path and img_path.exists():
                img = Image.open(img_path)
            else:
                raise FileNotFoundError("missing image")
        except Exception:
            # Fallback: create a gray placeholder image
            img = Image.new('RGB', (224, 224), color='lightgray')
        batch_images.append(image_processor(img))
        texts.append(s.text)
        questions.append(s.question)
        answers.append(s.answer)
        metas.append(s.meta or {})
    import torch
    images_tensor = torch.stack(batch_images, dim=0)
    return {
        "images": images_tensor,
        "texts": texts,
        "questions": questions,
        "answers": answers,
        "metas": metas,
    }


def build_dataloader(dataset, batch_size: int = 8, num_workers: int = 2, shuffle: bool = False, image_processor: Optional[ImageProcessor] = None) -> DataLoader:
    from functools import partial
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=shuffle,
        collate_fn=partial(default_collate, image_processor=image_processor),
    )

