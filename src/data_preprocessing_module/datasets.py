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

class IUXrayDataset(Dataset):
    """
    Indiana University Chest X-ray Dataset.
    Reads from indiana_reports.csv + indiana_projections.csv in the data directory.
    Expected layout:
        data/medical/iu/
            indiana_reports.csv      (uid, findings, impression, ...)
            indiana_projections.csv  (uid, filename, projection, ...)
            images/                  (PNG/JPG chest X-ray images)
    """

    def __init__(
        self,
        root: str,
        image_processor: Optional[ImageProcessor] = None,
        split: str = "all",
    ):
        self.root = root
        self.image_processor = image_processor or ImageProcessor()
        self.samples: List[Dict] = []

        import pandas as pd

        reports_path = os.path.join(root, "indiana_reports.csv")
        projections_path = os.path.join(root, "indiana_projections.csv")

        if not os.path.exists(reports_path) or not os.path.exists(projections_path):
            print(f"[WARN] IU X-ray data not found at {root}")
            return

        reports_df = pd.read_csv(reports_path)
        projections_df = pd.read_csv(projections_path)

        # Build uid → image filename mapping
        uid_to_images: Dict[Any, List[str]] = {}
        for _, row in projections_df.iterrows():
            uid = row.get("uid", "")
            filename = row.get("filename", "")
            if uid and filename:
                uid_to_images.setdefault(uid, []).append(str(filename))

        # Build samples from reports
        for _, row in reports_df.iterrows():
            uid = row.get("uid", "")
            findings = str(row.get("findings", "")) if pd.notna(row.get("findings")) else ""
            impression = str(row.get("impression", "")) if pd.notna(row.get("impression")) else ""

            # Combine findings and impression as the reference caption
            caption_parts = []
            if findings.strip():
                caption_parts.append(findings.strip())
            if impression.strip():
                caption_parts.append(impression.strip())
            caption = " ".join(caption_parts)

            if not caption.strip():
                continue

            # Get associated images
            images = uid_to_images.get(uid, [])
            if not images:
                continue

            for img_filename in images:
                img_path = os.path.join(root, "images", img_filename)
                if not os.path.exists(img_path):
                    # Try without subdirectory
                    img_path = os.path.join(root, img_filename)
                self.samples.append({
                    "image_path": img_path,
                    "captions": [caption],
                    "findings": findings.strip(),
                    "impression": impression.strip(),
                    "uid": uid,
                    "image_id": img_filename,
                })

        # Simple split: 80% train, 10% val, 10% test
        if split != "all":
            n = len(self.samples)
            if split == "train":
                self.samples = self.samples[: int(0.8 * n)]
            elif split == "val":
                self.samples = self.samples[int(0.8 * n) : int(0.9 * n)]
            elif split == "test":
                self.samples = self.samples[int(0.9 * n) :]

        print(f"[OK] IU X-ray dataset loaded: {len(self.samples)} samples (split={split})")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> Sample:
        sample = self.samples[idx]
        try:
            img = Image.open(sample["image_path"])
            return Sample(
                image_path=sample["image_path"],
                text=sample["captions"][0],
                meta={
                    "dataset": "iu_xray",
                    "captions": sample["captions"],
                    "findings": sample["findings"],
                    "impression": sample["impression"],
                    "uid": sample["uid"],
                },
            )
        except Exception as e:
            return Sample(
                image_path="placeholder",
                text=sample["captions"][0],
                meta={
                    "dataset": "iu_xray",
                    "captions": sample["captions"],
                    "error": str(e),
                },
            )

    def get_samples(self, num_samples: int = 100) -> List[Dict]:
        if len(self.samples) <= num_samples:
            return self.samples
        return random.sample(self.samples, num_samples)


class MIMICCXRDataset(Dataset):
    """
    MIMIC-CXR Dataset Loader.
    Expected layout (after PhysioNet download):
        data/medical/mimic-cxr/
            mimic-cxr-jpg/           (JPG images in p10/p11/... hierarchy)
            mimic_cxr_sectioned.csv  (study_id, findings, impression, ...)
            OR
            reports/                 (text reports as .txt files)
    """

    def __init__(
        self,
        root: str,
        image_processor: Optional[ImageProcessor] = None,
        split: str = "all",
        max_samples: Optional[int] = None,
    ):
        self.root = root
        self.image_processor = image_processor or ImageProcessor()
        self.samples: List[Dict] = []

        import pandas as pd

        # Try sectioned CSV first (most common format)
        sectioned_path = os.path.join(root, "mimic_cxr_sectioned.csv")
        if os.path.exists(sectioned_path):
            self._load_from_sectioned_csv(sectioned_path, pd)
        else:
            # Fallback: scan for images and pair with text reports
            self._load_from_directory(root)

        # Apply split
        if split != "all":
            n = len(self.samples)
            if split == "train":
                self.samples = self.samples[: int(0.8 * n)]
            elif split == "val":
                self.samples = self.samples[int(0.8 * n) : int(0.9 * n)]
            elif split == "test":
                self.samples = self.samples[int(0.9 * n) :]

        if max_samples and len(self.samples) > max_samples:
            self.samples = random.sample(self.samples, max_samples)

        print(f"[OK] MIMIC-CXR dataset loaded: {len(self.samples)} samples (split={split})")

    def _load_from_sectioned_csv(self, csv_path: str, pd) -> None:
        df = pd.read_csv(csv_path)
        img_root = os.path.join(self.root, "mimic-cxr-jpg")

        for _, row in df.iterrows():
            findings = str(row.get("findings", "")) if pd.notna(row.get("findings")) else ""
            impression = str(row.get("impression", "")) if pd.notna(row.get("impression")) else ""

            caption_parts = []
            if findings.strip():
                caption_parts.append(findings.strip())
            if impression.strip():
                caption_parts.append(impression.strip())
            caption = " ".join(caption_parts)

            if not caption.strip():
                continue

            # Try to find associated image
            study_id = str(row.get("study", row.get("study_id", "")))
            subject_id = str(row.get("subject_id", ""))

            # MIMIC-CXR-JPG image path pattern
            img_path = ""
            if subject_id and study_id:
                prefix = f"p{subject_id[:2]}"
                candidate = os.path.join(
                    img_root, prefix, f"p{subject_id}", f"s{study_id}"
                )
                if os.path.exists(candidate):
                    # Find first DICOM/JPG in the study directory
                    for f in os.listdir(candidate):
                        if f.endswith((".jpg", ".png", ".dcm")):
                            img_path = os.path.join(candidate, f)
                            break

            self.samples.append({
                "image_path": img_path,
                "captions": [caption],
                "findings": findings.strip(),
                "impression": impression.strip(),
                "study_id": study_id,
                "image_id": study_id,
            })

    def _load_from_directory(self, root: str) -> None:
        """Fallback: scan directory for image-report pairs."""
        image_extensions = [".jpg", ".jpeg", ".png"]
        if os.path.exists(root):
            for dirpath, _, filenames in os.walk(root):
                for f in filenames:
                    if any(f.lower().endswith(ext) for ext in image_extensions):
                        img_path = os.path.join(dirpath, f)
                        # Try to find a matching report
                        report_path = os.path.splitext(img_path)[0] + ".txt"
                        caption = f"Medical image: {f}"
                        if os.path.exists(report_path):
                            with open(report_path, "r", encoding="utf-8", errors="ignore") as rf:
                                caption = rf.read().strip()
                        self.samples.append({
                            "image_path": img_path,
                            "captions": [caption],
                            "findings": caption,
                            "impression": "",
                            "study_id": f,
                            "image_id": f,
                        })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> Sample:
        sample = self.samples[idx]
        try:
            if sample["image_path"] and os.path.exists(sample["image_path"]):
                img = Image.open(sample["image_path"])
            else:
                img = Image.new("RGB", (224, 224), color="black")
            return Sample(
                image_path=sample["image_path"],
                text=sample["captions"][0],
                meta={
                    "dataset": "mimic_cxr",
                    "captions": sample["captions"],
                    "findings": sample["findings"],
                    "impression": sample["impression"],
                    "study_id": sample["study_id"],
                },
            )
        except Exception as e:
            return Sample(
                image_path="placeholder",
                text=sample["captions"][0],
                meta={
                    "dataset": "mimic_cxr",
                    "captions": sample["captions"],
                    "error": str(e),
                },
            )

    def get_samples(self, num_samples: int = 100) -> List[Dict]:
        if len(self.samples) <= num_samples:
            return self.samples
        return random.sample(self.samples, num_samples)
