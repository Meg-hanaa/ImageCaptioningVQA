"""
Medical Knowledge Integration Module
Provides RadLex-based anatomical ontology, clinical finding validation,
and knowledge-grounded caption enrichment for medical image captioning.
"""

import json
import os
import logging
from typing import Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
#  Curated medical knowledge (embedded – no external dependency)      #
# ------------------------------------------------------------------ #

RADLEX_ANATOMY = {
    # Thoracic structures
    "heart", "cardiac silhouette", "left ventricle", "right ventricle",
    "left atrium", "right atrium", "aorta", "aortic arch", "aortic knob",
    "pulmonary artery", "superior vena cava", "inferior vena cava",
    # Pulmonary
    "lung", "lungs", "right lung", "left lung", "upper lobe", "middle lobe",
    "lower lobe", "lingula", "hilum", "hila", "bronchus", "bronchi",
    "trachea", "carina", "pulmonary vasculature",
    # Pleura / diaphragm
    "pleura", "pleural space", "costophrenic angle", "diaphragm",
    "right hemidiaphragm", "left hemidiaphragm",
    # Mediastinum
    "mediastinum", "anterior mediastinum", "posterior mediastinum",
    "paratracheal", "subcarinal",
    # Musculoskeletal
    "rib", "ribs", "clavicle", "scapula", "sternum", "spine",
    "thoracic spine", "vertebral body",
    # Soft tissue
    "soft tissue", "subcutaneous", "breast shadow",
}

RADLEX_FINDINGS = {
    # Cardiac
    "cardiomegaly", "pericardial effusion", "cardiac enlargement",
    # Pulmonary
    "pneumonia", "consolidation", "ground-glass opacity", "atelectasis",
    "pulmonary edema", "pleural effusion", "pneumothorax", "emphysema",
    "fibrosis", "interstitial disease", "bronchiectasis", "cavity",
    "nodule", "mass", "opacity", "opacities", "infiltrate", "infiltrates",
    "air bronchograms", "air trapping",
    # Vascular
    "congestion", "pulmonary hypertension", "aortic calcification",
    "vascular redistribution",
    # Lines and tubes
    "endotracheal tube", "central line", "chest tube", "nasogastric tube",
    "pacemaker", "icd lead", "port-a-cath", "picc line",
    # Skeletal
    "fracture", "degenerative changes", "scoliosis", "compression fracture",
    # Other
    "hiatal hernia", "free air", "subcutaneous emphysema",
    "widened mediastinum", "tortuous aorta",
}

LATERALITY_MODIFIERS = {
    "bilateral", "unilateral", "left", "right",
    "left-sided", "right-sided", "bibasilar",
    "apical", "basal", "perihilar", "peripheral",
}

SEVERITY_MODIFIERS = {
    "mild", "moderate", "severe", "small", "large", "trace",
    "minimal", "significant", "extensive", "subtle",
}

NORMAL_DESCRIPTORS = {
    "normal", "unremarkable", "clear", "no acute", "no significant",
    "stable", "unchanged", "within normal limits", "wnl",
}


class MedicalKnowledgeBase:
    """
    Validates and enriches medical captions using curated radiology ontology.
    """

    def __init__(self, extra_kb_path: Optional[str] = None):
        self.anatomy = set(RADLEX_ANATOMY)
        self.findings = set(RADLEX_FINDINGS)
        self.laterality = set(LATERALITY_MODIFIERS)
        self.severity = set(SEVERITY_MODIFIERS)
        self.normal_desc = set(NORMAL_DESCRIPTORS)

        # Load any extra knowledge from JSON
        if extra_kb_path and os.path.exists(extra_kb_path):
            self._load_extra(extra_kb_path)

    def _load_extra(self, path: str) -> None:
        try:
            with open(path, "r") as f:
                data = json.load(f)
            if "radiology_terms" in data:
                self.anatomy.update(data["radiology_terms"].get("anatomy", []))
                self.findings.update(data["radiology_terms"].get("findings", []))
            logger.info(f"Loaded extra knowledge from {path}")
        except Exception as e:
            logger.warning(f"Failed to load extra KB: {e}")

    # ------------------------------------------------------------------ #
    #  Validation
    # ------------------------------------------------------------------ #
    def validate_medical_caption(self, caption: str) -> float:
        """
        Score how well a caption uses valid medical terminology.
        Returns 0.0 (no valid terms) to 1.0 (rich valid terminology).
        """
        caption_lower = caption.lower()
        found_anatomy = [t for t in self.anatomy if t in caption_lower]
        found_findings = [t for t in self.findings if t in caption_lower]
        found_lateral = [t for t in self.laterality if t in caption_lower]
        found_normal = [t for t in self.normal_desc if t in caption_lower]

        total_found = len(found_anatomy) + len(found_findings) + len(found_lateral) + len(found_normal)

        if total_found == 0:
            return 0.1  # Non-medical caption

        # Score based on diversity and quantity
        score = min(1.0, total_found / 8.0)  # 8+ terms = perfect

        # Bonus for having both anatomy + finding (well-structured report)
        if found_anatomy and found_findings:
            score = min(1.0, score + 0.15)

        # Bonus for laterality (precise localisation)
        if found_lateral:
            score = min(1.0, score + 0.1)

        return round(score, 3)

    def detect_hallucinated_findings(self, caption: str) -> List[str]:
        """
        Identify potentially hallucinated medical claims that
        mix contradictory or impossible combinations.
        """
        caption_lower = caption.lower()
        issues = []

        # Contradictory findings
        contradictions = [
            ("normal", "cardiomegaly"),
            ("clear lungs", "consolidation"),
            ("clear lungs", "pneumonia"),
            ("no effusion", "pleural effusion"),
            ("no pneumothorax", "pneumothorax"),
            ("unremarkable", "mass"),
        ]
        for term_a, term_b in contradictions:
            if term_a in caption_lower and term_b in caption_lower:
                # Check that the positive finding is NOT negated
                neg_pos = caption_lower.rfind("no " + term_b)
                pos_pos = caption_lower.rfind(term_b)
                if neg_pos == -1 or pos_pos > neg_pos + len("no " + term_b):
                    issues.append(
                        f"Contradictory: '{term_a}' and '{term_b}' found together"
                    )

        # Impossible laterality
        if "bilateral pneumothorax" in caption_lower and "unilateral" in caption_lower:
            issues.append("Contradictory laterality: bilateral + unilateral")

        return issues

    def enrich_caption(self, caption: str, image_type: str = "chest_xray") -> str:
        """
        Augment a basic caption with knowledge-grounded context.
        E.g., if 'cardiomegaly' is mentioned, add contextual note.
        """
        enrichments = {
            "cardiomegaly": " (enlarged cardiac silhouette, CTR > 0.5)",
            "pleural effusion": " (fluid in the pleural space)",
            "pneumothorax": " (air in the pleural space)",
            "atelectasis": " (partial lung collapse)",
            "consolidation": " (airspace opacification suggesting infection or fluid)",
            "pulmonary edema": " (fluid in lung parenchyma, often cardiogenic)",
        }

        enriched = caption
        caption_lower = caption.lower()
        for term, context in enrichments.items():
            if term in caption_lower and context not in enriched:
                # Insert context after the term
                idx = caption_lower.find(term)
                end_idx = idx + len(term)
                enriched = enriched[:end_idx] + context + enriched[end_idx:]
                # Update lowercase version for next iteration
                caption_lower = enriched.lower()

        return enriched

    def get_expected_structures(self, image_type: str = "chest_xray") -> Set[str]:
        """Return the set of anatomical structures expected in a given image type."""
        if image_type == "chest_xray":
            return {
                "heart", "lungs", "mediastinum", "diaphragm",
                "costophrenic angle", "trachea", "hilum",
            }
        return self.anatomy  # fallback: all
