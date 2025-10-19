import os
import json
import random
from typing import Any, Dict, List, Optional, Tuple
from PIL import Image
from torch.utils.data import Dataset
from .processors import ImageProcessor, Sample

class COCODataset(Dataset):
    def __init__(self, root: str, ann_path: str = None, image_processor: Optional[ImageProcessor] = None):
        self.root = root
        self.image_processor = image_processor or ImageProcessor()
        self.samples = []

        # Try to find annotation file
        if ann_path and os.path.exists(ann_path):
            self.ann = json.load(open(ann_path, 'r', encoding='utf-8'))
            self.id_to_filename = {img['id']: img['file_name'] for img in self.ann['images']}
            imgid_to_caps = {}
            for ann in self.ann['annotations']:
                imgid_to_caps.setdefault(ann['image_id'], []).append(ann['caption'])
            for img_id, fn in self.id_to_filename.items():
                caps = imgid_to_caps.get(img_id, [])
                if caps:
                    self.samples.append({
                        "image_path": os.path.join(root, fn),
                        "captions": caps,
                        "image_id": img_id
                    })
        else:
            # Fallback: scan directory for images
            if os.path.exists(root):
                image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
                for file in os.listdir(root):
                    if any(file.lower().endswith(ext) for ext in image_extensions):
                        self.samples.append({
                            "image_path": os.path.join(root, file),
                            "captions": [f"An image of {file}"],
                            "image_id": file
                        })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> Sample:
        sample = self.samples[idx]
        try:
            img = Image.open(sample["image_path"])
            return Sample(
                image_path=sample["image_path"],
                text=sample["captions"][0] if sample["captions"] else "An image",
                meta={"dataset": "coco", "captions": sample["captions"]}
            )
        except Exception as e:
            # Return a placeholder if image can't be loaded
            return Sample(
                image_path="placeholder",
                text=sample["captions"][0] if sample["captions"] else "An image",
                meta={"dataset": "coco", "captions": sample["captions"], "error": str(e)}
            )

    def get_samples(self, num_samples: int = 100) -> List[Dict]:
        """Get random samples for evaluation"""
        if len(self.samples) <= num_samples:
            return self.samples
        return random.sample(self.samples, num_samples)

class FlickrDataset(Dataset):
    def __init__(self, root: str, captions_file: str = None, image_processor: Optional[ImageProcessor] = None):
        self.root = root
        self.image_processor = image_processor or ImageProcessor()
        self.samples = []

        # Try to find captions file
        if captions_file and os.path.exists(captions_file):
            with open(captions_file, 'r', encoding='utf-8') as f:
                for line in f:
                    parts = line.strip().split('\t')
                    if len(parts) >= 2:
                        fn, cap = parts[0], parts[1]
                        self.samples.append({
                            "image_path": os.path.join(root, fn),
                            "captions": [cap],
                            "image_id": fn
                        })
        else:
            # Fallback: scan directory for images
            if os.path.exists(root):
                image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
                for file in os.listdir(root):
                    if any(file.lower().endswith(ext) for ext in image_extensions):
                        self.samples.append({
                            "image_path": os.path.join(root, file),
                            "captions": [f"An image of {file}"],
                            "image_id": file
                        })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> Sample:
        sample = self.samples[idx]
        try:
            img = Image.open(sample["image_path"])
            return Sample(
                image_path=sample["image_path"],
                text=sample["captions"][0] if sample["captions"] else "An image",
                meta={"dataset": "flickr", "captions": sample["captions"]}
            )
        except Exception as e:
            return Sample(
                image_path="placeholder",
                text=sample["captions"][0] if sample["captions"] else "An image",
                meta={"dataset": "flickr", "captions": sample["captions"], "error": str(e)}
            )

    def get_samples(self, num_samples: int = 100) -> List[Dict]:
        """Get random samples for evaluation"""
        if len(self.samples) <= num_samples:
            return self.samples
        return random.sample(self.samples, num_samples)

class VQADataset(Dataset):
    def __init__(self, root: str, questions_file: str = None, annotations_file: str = None, image_processor: Optional[ImageProcessor] = None):
        self.root = root
        self.image_processor = image_processor or ImageProcessor()
        self.samples = []

        # Try to find VQA files
        if questions_file and os.path.exists(questions_file):
            with open(questions_file, 'r') as f:
                questions_data = json.load(f)

            # Load annotations if available
            annotations = {}
            if annotations_file and os.path.exists(annotations_file):
                with open(annotations_file, 'r') as f:
                    annotations_data = json.load(f)
                    for ann in annotations_data['annotations']:
                        annotations[ann['question_id']] = ann['answers']

            # Process questions
            for question in questions_data['questions'][:1000]:  # Limit to 1000 for evaluation
                qid = question['question_id']
                answers = annotations.get(qid, [{"answer": "Unknown"}])
                most_common_answer = max(set(ans['answer'] for ans in answers), key=lambda x: sum(1 for ans in answers if ans['answer'] == x))

                self.samples.append({
                    "question_id": qid,
                    "question": question['question'],
                    "image_id": question['image_id'],
                    "answer": most_common_answer,
                    "image_path": f"COCO_val2014_{question['image_id']:012d}.jpg"
                })
        else:
            # Create dummy VQA samples for testing
            for i in range(100):
                self.samples.append({
                    "question_id": i,
                    "question": f"What is in this image {i}?",
                    "image_id": i,
                    "answer": f"Object {i}",
                    "image_path": f"image_{i}.jpg"
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> Sample:
        sample = self.samples[idx]
        try:
            # Try to load actual image
            image_path = os.path.join(self.root, sample["image_path"])
            if os.path.exists(image_path):
                img = Image.open(image_path)
            else:
                # Create placeholder image
                img = Image.new('RGB', (224, 224), color='lightgray')

            return Sample(
                image_path=image_path,
                text=sample["answer"],
                meta={
                    "dataset": "vqa",
                    "question": sample["question"],
                    "question_id": sample["question_id"]
                }
            )
        except Exception as e:
            return Sample(
                image_path="placeholder",
                text=sample["answer"],
                meta={
                    "dataset": "vqa",
                    "question": sample["question"],
                    "question_id": sample["question_id"],
                    "error": str(e)
                }
            )

    def get_samples(self, num_samples: int = 100) -> List[Dict]:
        """Get random samples for evaluation"""
        if len(self.samples) <= num_samples:
            return self.samples
        return random.sample(self.samples, num_samples)

# Note: OK-VQA, Visual Genome, VizWiz, Conceptual Captions, and other specialized datasets
# have been removed as they are not needed for the current implementation.
# They can be added back later if needed for specific use cases.
