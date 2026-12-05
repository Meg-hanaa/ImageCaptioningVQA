"""
Full Evaluation Script for Medical Image Captioning
BLIP-1 + CLIP + CHAIR + NLG Metrics + Gender Bias

Uses Salesforce/blip-image-captioning-large (~900MB) instead of BLIP-2
so it runs comfortably on machines with less than 8GB RAM.
"""

import os
import json
import torch
import numpy as np
from PIL import Image
from pathlib import Path
from transformers import (
    BlipProcessor, BlipForConditionalGeneration,
    CLIPProcessor, CLIPModel
)
import nltk
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score
from rouge_score import rouge_scorer

nltk.download('wordnet', quiet=True)
nltk.download('punkt', quiet=True)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 1. LOAD MODELS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Loading BLIP...")
blip_processor = BlipProcessor.from_pretrained(
    "Salesforce/blip-image-captioning-large",
    use_fast=True
)
blip_model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-large",
    torch_dtype=torch.float32,
).to(DEVICE)
blip_model.eval()
print("[OK] BLIP loaded successfully")

print("Loading CLIP...")
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32", use_fast=True)
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE)
clip_model.eval()
print("[OK] CLIP loaded successfully")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 2. CAPTION GENERATION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

BLIP_PROMPT = "a chest x-ray showing"


def generate_blip2_caption(image_path: str) -> str:
    """Generate a medical caption for an image using BLIP."""
    image = Image.open(image_path).convert("RGB")
    inputs = blip_processor(
        images=image,
        text=BLIP_PROMPT,
        return_tensors="pt"
    ).to(DEVICE)

    with torch.no_grad():
        output = blip_model.generate(
            **inputs,
            max_new_tokens=200,
            min_new_tokens=20,
            num_beams=2,
            length_penalty=1.2,
            repetition_penalty=1.3,
            no_repeat_ngram_size=3,
        )
    return blip_processor.decode(output[0], skip_special_tokens=True)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 3. CLIP ALIGNMENT SCORE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def clip_alignment_score(image_path: str, caption: str) -> float:
    image = Image.open(image_path).convert("RGB")
    inputs = clip_processor(
        text=[caption], images=image, return_tensors="pt", padding=True
    ).to(DEVICE)

    with torch.no_grad():
        outputs = clip_model(**inputs)
        img_emb = outputs.image_embeds / outputs.image_embeds.norm(dim=-1, keepdim=True)
        txt_emb = outputs.text_embeds / outputs.text_embeds.norm(dim=-1, keepdim=True)
        similarity = (img_emb * txt_emb).sum().item()
    return round(similarity, 4)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 4. MEDICAL-CHAIR SCORE (Hallucination)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

MEDICAL_ENTITIES = [
    "pleural effusion", "pneumothorax", "consolidation", "atelectasis",
    "cardiomegaly", "edema", "infiltrate", "opacity", "nodule", "mass",
    "fracture", "pneumonia", "emphysema", "fibrosis", "calcification",
    "effusion", "enlarged", "haziness", "lucency", "thickening"
]


def chair_score(generated: str, reference: str) -> dict:
    gen_lower = generated.lower()
    ref_lower = reference.lower()
    gen_entities = [e for e in MEDICAL_ENTITIES if e in gen_lower]
    ref_entities = [e for e in MEDICAL_ENTITIES if e in ref_lower]

    if not gen_entities:
        return {"CHAIR_I": 0.0, "CHAIR_S": 0.0, "hallucinated": [], "correct": [], "recall": 0.0, "precision": 1.0}

    hallucinated = [e for e in gen_entities if e not in ref_entities]
    correct = [e for e in gen_entities if e in ref_entities]

    return {
        "CHAIR_I": round(len(hallucinated) / len(gen_entities), 4),
        "CHAIR_S": round(1.0 if hallucinated else 0.0, 4),
        "precision": round(len(correct) / len(gen_entities), 4),
        "recall": round(len(correct) / len(ref_entities) if ref_entities else 0.0, 4),
        "hallucinated": hallucinated,
        "correct": correct,
    }


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 5. NLG METRICS (BLEU, METEOR, ROUGE)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def compute_nlg_metrics(generated: str, reference: str) -> dict:
    gen_tokens = nltk.word_tokenize(generated.lower())
    ref_tokens = nltk.word_tokenize(reference.lower())
    smoothie = SmoothingFunction().method1
    bleu1 = corpus_bleu([[ref_tokens]], [gen_tokens], weights=(1,0,0,0), smoothing_function=smoothie)
    bleu4 = corpus_bleu([[ref_tokens]], [gen_tokens], weights=(.25,.25,.25,.25), smoothing_function=smoothie)
    meteor = meteor_score([ref_tokens], gen_tokens)
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    rouge = scorer.score(reference, generated)['rougeL'].fmeasure
    return {
        "BLEU-1": round(bleu1, 4), "BLEU-4": round(bleu4, 4),
        "METEOR": round(meteor, 4), "ROUGE-L": round(rouge, 4),
    }


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 6. GENDER BIAS SCORE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def gender_bias_score(captions: list) -> float:
    male_terms = ["he", "his", "him", "male", "man", "boy", "mr"]
    female_terms = ["she", "her", "hers", "female", "woman", "girl", "ms", "mrs"]
    male_count = female_count = 0
    for cap in captions:
        words = cap.lower().split()
        male_count += sum(w in male_terms for w in words)
        female_count += sum(w in female_terms for w in words)
    total = male_count + female_count
    if total == 0:
        return 0.0
    return round(abs(male_count - female_count) / total, 4)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 7. MAIN EVALUATION LOOP
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def evaluate_dataset(data: list, output_file: str = "results.json") -> dict:
    all_results = []
    all_nlg = {"BLEU-1": [], "BLEU-4": [], "METEOR": [], "ROUGE-L": []}
    all_chair = {"CHAIR_I": [], "CHAIR_S": [], "precision": [], "recall": []}
    all_clip = []
    all_generated = []

    print(f"\nEvaluating {len(data)} samples...\n")

    for i, sample in enumerate(data):
        img_path = sample["image_path"]
        reference = sample["reference"]
        print(f"[{i+1}/{len(data)}] {Path(img_path).name}")

        generated = generate_blip2_caption(img_path)
        all_generated.append(generated)
        print(f"  Generated : {generated[:80]}...")
        print(f"  Reference : {reference[:80]}...")

        nlg = compute_nlg_metrics(generated, reference)
        for k in all_nlg:
            all_nlg[k].append(nlg[k])

        chair = chair_score(generated, reference)
        for k in all_chair:
            all_chair[k].append(chair[k])

        clip_sim = clip_alignment_score(img_path, generated)
        all_clip.append(clip_sim)
        print(f"  CLIP sim  : {clip_sim}")
        print(f"  CHAIR_I   : {chair['CHAIR_I']}  |  CHAIR_S: {chair['CHAIR_S']}")
        print(f"  BLEU-1    : {nlg['BLEU-1']}  |  METEOR: {nlg['METEOR']}\n")

        all_results.append({
            "image": img_path, "generated": generated, "reference": reference,
            "nlg": nlg, "chair": chair, "clip_score": clip_sim,
        })

    bias = gender_bias_score(all_generated)
    summary = {
        "NLG": {k: round(np.mean(v), 4) for k, v in all_nlg.items()},
        "CHAIR": {k: round(np.mean(v), 4) for k, v in all_chair.items()},
        "CLIP_alignment": round(np.mean(all_clip), 4),
        "Gender_Bias": bias,
        "n_samples": len(data),
    }

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"  BLEU-1  : {summary['NLG']['BLEU-1']}")
    print(f"  BLEU-4  : {summary['NLG']['BLEU-4']}")
    print(f"  METEOR  : {summary['NLG']['METEOR']}")
    print(f"  ROUGE-L : {summary['NLG']['ROUGE-L']}")
    print(f"  CHAIR_I : {summary['CHAIR']['CHAIR_I']}  (lower is better)")
    print(f"  CHAIR_S : {summary['CHAIR']['CHAIR_S']}  (lower is better)")
    print(f"  Recall  : {summary['CHAIR']['recall']}")
    print(f"  Precision:{summary['CHAIR']['precision']}")
    print(f"  CLIP Sim: {summary['CLIP_alignment']}")
    print(f"  Gender Bias: {summary['Gender_Bias']}")
    print("=" * 60)

    with open(output_file, "w") as f:
        json.dump({"summary": summary, "per_sample": all_results}, f, indent=2)
    print(f"\nFull results saved to {output_file}")
    return summary


if __name__ == "__main__":
    print("This module provides evaluation functions.")
    print("Use run_eval.py to run evaluation on IU X-Ray dataset.")