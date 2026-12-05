# CLIP model wrapper for image-text similarity

from typing import List, Tuple
from PIL import Image
import torch
from pathlib import Path
import warnings
from .gpu_utils import get_device, is_gpu_available, clear_gpu_cache, get_memory_info
warnings.filterwarnings("ignore")


class CLIPWrapper:
    def __init__(self):
        self.description = "CLIP model for image-text similarity"
        self.device = get_device()
        self.gpu_available = is_gpu_available()

        # Try to load real CLIP model
        self.available = False
        try:
            import clip
            print("Loading CLIP model...")
            self.model, self.preprocess = clip.load("ViT-B/32", device=self.device)
            self.available = True
            print("CLIP model loaded successfully")
        except ImportError:
            print("CLIP not installed. Please install with: pip install git+https://github.com/openai/CLIP.git")
            raise
        except Exception as e:
            print(f"Failed to load CLIP model: {str(e)}")
            raise

    def _encode_prompts(self, prompts: List[str], clip):
        import torch
        tokens = clip.tokenize(prompts).to(self.device)
        with torch.no_grad():
            text_features = self.model.encode_text(tokens)
        # Normalize for cosine similarity
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        return text_features

    def _best_match(self, image_features, prompts: List[str], clip) -> Tuple[str, float]:
        import torch
        text_features = self._encode_prompts(prompts, clip)
        # Cosine similarity since both are normalized
        sims = (image_features @ text_features.T).squeeze(0)  # (num_prompts)
        score, idx = torch.max(sims, dim=0)
        return prompts[idx.item()], score.item()

    def generate_caption(self, image: Image.Image) -> str:
        """Generate a detailed and structured caption by:
        1) Detecting the coarse domain with CLIP (e.g., cake/food, cyclist/person, vehicle, landscape).
        2) Ranking domain-specific phrase sets and composing a comprehensive caption.
        3) Adding contextual details and descriptive elements.
        """
        if not self.available:
            return "A person in an image (CLIP not available)"

        try:
            # Import clip here to avoid issues if not available
            import clip
            import torch

            # Simple caption generation using CLIP (structured)
            image_input = self.preprocess(image).unsqueeze(0).to(self.device)

            # Get normalized image features
            with torch.no_grad():
                image_features = self.model.encode_image(image_input)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)

            # Step 1: Coarse domain detection with more specific prompts
            domain_prompts = [
                "a medical x-ray image",
                "a chest x-ray",
                "an mri scan",
                "a medical scan",
                "a person walking",
                "a person sitting",
                "a cyclist riding a bicycle",
                "a runner jogging",
                "a bicycle on the street",
                "a car driving",
                "a motorcycle parked",
                "a wedding cake",
                "a birthday cake",
                "a dessert on a plate",
                "food on a table",
                "a flower bouquet",
                "flowers in a vase",
                "a floral arrangement",
                "roses and flowers",
                "a building with windows",
                "a house with a garden",
                "a landscape with trees",
                "a mountain landscape",
                "a beach scene",
                "an animal in nature",
                "a pet dog",
                "a cat sitting",
                "an object on a table",
                "furniture in a room",
                "a kitchen scene",
                "a living room",
                "a bedroom",
                "a bathroom",
            ]
            best_domain, score_domain = self._best_match(image_features, domain_prompts, clip)

            def include(score, thr):
                return score is not None and score >= thr

            # Step 2: Domain-specific composition
            if "x-ray" in best_domain or "medical" in best_domain or "scan" in best_domain:
                scan_types = [
                    "a chest x-ray",
                    "a dental x-ray",
                    "a bone x-ray",
                    "an mri scan",
                    "a ct scan",
                ]
                views = [
                    "in frontal view",
                    "in lateral view",
                    "showing the spine",
                    "showing ribs",
                    "showing lungs",
                ]

                best_scan, sc_scan = self._best_match(image_features, scan_types, clip)
                best_view, sc_view = self._best_match(image_features, views, clip)

                parts: List[str] = [best_scan if include(sc_scan, 0.20) else "a medical image"]
                if include(sc_view, 0.18):
                    parts.append(best_view)

                caption = ", ".join(parts)
                return caption[0].upper() + caption[1:]

            if "cake" in best_domain or "dessert" in best_domain or "food" in best_domain:
                # Cake/dessert template
                tiers = [
                    "a one-tier cake",
                    "a two-tier cake",
                    "a three-tier cake",
                    "a multi-tier cake",
                ]
                occasions = [
                    "a wedding cake",
                    "an engagement cake",
                    "a birthday cake",
                    "a celebration cake",
                ]
                decorations = [
                    "fresh roses",
                    "fondant flowers",
                    "buttercream piping",
                    "edible pearls",
                    "macarons",
                    "gold accents",
                    "a cake topper",
                    "a ring topper",
                    "sprinkles",
                    "a drip glaze",
                ]
                colors = [
                    "pink and white",
                    "white",
                    "gold",
                    "red",
                    "pastel colors",
                ]
                bases = [
                    "on a gold cake board",
                    "on a white stand",
                    "on a glass stand",
                ]

                best_tier, sc_tier = self._best_match(image_features, tiers, clip)
                best_occ, sc_occ = self._best_match(image_features, occasions, clip)
                best_dec, sc_dec = self._best_match(image_features, decorations, clip)
                dec_prompts = decorations.copy()
                if best_dec in dec_prompts:
                    dec_prompts.remove(best_dec)
                second_dec, sc_dec2 = self._best_match(image_features, dec_prompts, clip)
                best_color, sc_color = self._best_match(image_features, colors, clip)
                best_base, sc_base = self._best_match(image_features, bases, clip)

                parts: List[str] = []
                parts.append(best_tier if include(sc_tier, 0.20) else "a cake")
                if include(sc_occ, 0.20):
                    parts.append(best_occ)
                decs: List[str] = []
                if include(sc_dec, 0.22):
                    decs.append(best_dec)
                if include(sc_dec2, 0.24):
                    decs.append(second_dec)
                if decs:
                    parts.append("with " + " and ".join(decs))
                if include(sc_color, 0.18):
                    parts.append(f"in {best_color} tones")
                if include(sc_base, 0.20):
                    parts.append(best_base)
                caption = ", ".join(parts)
                return caption[0].upper() + caption[1:]

            # Flower/bouquet template
            if "flower" in best_domain or "bouquet" in best_domain or "floral" in best_domain or "roses" in best_domain:
                flower_types = [
                    "roses",
                    "tulips",
                    "lilies",
                    "mixed flowers",
                    "white flowers",
                    "pink flowers",
                    "red flowers",
                ]
                arrangements = [
                    "a bouquet",
                    "a floral arrangement",
                    "flowers in a vase",
                    "a flower arrangement",
                ]
                styles = [
                    "wrapped in paper",
                    "with greenery",
                    "with baby's breath",
                    "tied with a ribbon",
                    "in a decorative wrap",
                ]
                colors = [
                    "white and green",
                    "pink and white",
                    "red and white",
                    "pastel colors",
                    "vibrant colors",
                ]
                
                arr, sc_arr = self._best_match(image_features, arrangements, clip)
                ftype, sc_ftype = self._best_match(image_features, flower_types, clip)
                style, sc_style = self._best_match(image_features, styles, clip)
                col, sc_col = self._best_match(image_features, colors, clip)
                
                parts = []
                if include(sc_arr, 0.20):
                    parts.append(arr)
                if include(sc_ftype, 0.22):
                    parts.append(f"of {ftype}")
                if include(sc_style, 0.18):
                    parts.append(style)
                if include(sc_col, 0.18):
                    parts.append(f"in {col}")
                
                if parts:
                    caption = ", ".join(parts)
                    return caption[0].upper() + caption[1:]
                else:
                    return "A floral arrangement"

            # Sports/cyclist/person template
            if "cyclist" in best_domain or "bicycle" in best_domain or "runner" in best_domain or "person" in best_domain or "walking" in best_domain or "sitting" in best_domain or "jogging" in best_domain:
                subjects = [
                    "a man",
                    "a woman",
                    "a person",
                    "a group of people",
                ]
                activities = [
                    "cycling",
                    "mountain biking",
                    "road cycling",
                    "running",
                    "walking",
                ]
                gear = [
                    "wearing a helmet",
                    "wearing sports jersey",
                    "with a backpack",
                    "wearing sunglasses",
                ]
                vehicles = [
                    "on a bicycle",
                    "on a mountain bike",
                    "on a road bike",
                ]
                environments = [
                    "on a road",
                    "on a trail",
                    "in a park",
                    "in the city",
                ]

                subj, sc_subj = self._best_match(image_features, subjects, clip)
                act, sc_act = self._best_match(image_features, activities, clip)
                veh, sc_veh = self._best_match(image_features, vehicles, clip)
                env, sc_env = self._best_match(image_features, environments, clip)
                g1, sc_g1 = self._best_match(image_features, gear, clip)
                gear2_list = gear.copy()
                if g1 in gear2_list:
                    gear2_list.remove(g1)
                g2, sc_g2 = self._best_match(image_features, gear2_list, clip)

                parts: List[str] = []
                parts.append(subj if include(sc_subj, 0.20) else "a person")
                if include(sc_act, 0.22):
                    parts.append(act)
                if include(sc_veh, 0.20):
                    parts.append(veh)
                if include(sc_env, 0.18):
                    parts.append(env)
                gears: List[str] = []
                if include(sc_g1, 0.20):
                    gears.append(g1)
                if include(sc_g2, 0.22):
                    gears.append(g2)
                if gears:
                    parts.append("and " + " and ".join(gears))

                caption = ", ".join(parts)
                return caption[0].upper() + caption[1:]

            # Generic fallback template
            subjects = ["a person", "an animal", "a vehicle", "a building", "a landscape", "an object"]
            actions = ["standing", "running", "riding a bicycle", "sitting", "walking"]
            settings = ["outdoor", "indoor", "daytime", "night"]
            locations = ["on a street", "in a park", "in a room", "near water"]

            subj, sc_subj = self._best_match(image_features, subjects, clip)
            act, sc_act = self._best_match(image_features, actions, clip)
            sett, sc_sett = self._best_match(image_features, settings, clip)
            loc, sc_loc = self._best_match(image_features, locations, clip)

            parts: List[str] = []
            parts.append(subj if include(sc_subj, 0.18) else "an image")
            if include(sc_act, 0.18):
                parts.append(act)
            if include(sc_sett, 0.18):
                parts.append(sett)
            if include(sc_loc, 0.18):
                parts.append(loc)
            caption = ", ".join(parts)
            return caption[0].upper() + caption[1:]

        except Exception as e:
            return f"An image (CLIP error: {e})"

    # ------------------------------------------------------------------ #
    #  Medical (chest X-ray) report retrieval                              #
    # ------------------------------------------------------------------ #
    # One group per anatomical area; CLIP picks the best-matching sentence in each
    # group, giving a structured report in the style of the IU X-ray reports.
    # (generate_caption() first guesses a *general* scene domain, so chest X-rays
    # could end up described as "a person with a backpack".)
    MEDICAL_SENTENCE_GROUPS = {
        "heart": [
            "the heart size is normal.",
            "the heart is mildly enlarged.",
            "cardiomegaly is present.",
        ],
        "mediastinum": [
            "the mediastinal contours are normal.",
            "the mediastinum is widened.",
            "the aorta is tortuous.",
        ],
        "lungs": [
            "the lungs are clear.",
            "there is a focal airspace opacity.",
            "there are bibasilar opacities consistent with atelectasis.",
            "there is diffuse interstitial opacity.",
            "the lungs are hyperexpanded.",
            "there is a nodular opacity in the lung.",
        ],
        "pleura": [
            "no pleural effusion.",
            "there is a small pleural effusion.",
            "there are bilateral pleural effusions.",
        ],
        "pneumothorax": [
            "no pneumothorax.",
            "there is a pneumothorax.",
        ],
        "bones": [
            "the osseous structures are intact.",
            "there are degenerative changes of the thoracic spine.",
            "there is an old rib fracture.",
        ],
        "impression": [
            "no acute cardiopulmonary abnormality.",
            "no acute cardiopulmonary disease.",
            "findings concerning for pneumonia.",
            "findings consistent with congestive heart failure.",
            "chronic obstructive pulmonary disease.",
        ],
    }

    def generate_medical_caption(self, image: Image.Image) -> str:
        """Retrieval-style chest X-ray report: best CLIP match per anatomical group."""
        if not self.available:
            return "[CLIP not available]"
        import clip
        import torch

        image_input = self.preprocess(image.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.no_grad():
            image_features = self.model.encode_image(image_input)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        sentences = []
        for group in self.MEDICAL_SENTENCE_GROUPS.values():
            best, _ = self._best_match(image_features, group, clip)
            sentences.append(best)
        return " ".join(sentences)

    def answer_question(self, image: Image.Image, question: str) -> str:
        """Answer question using CLIP zero-shot classification"""
        if not self.available:
            return "I cannot answer questions (CLIP not available)"

        try:
            import clip
            question_lower = question.lower()
            print(f"[CLIP VQA] Question: {question}")
            
            # Handle color questions
            if "color" in question_lower or "colour" in question_lower:
                color_options = [
                    "white", "black", "red", "blue", "green", "yellow", 
                    "pink", "purple", "orange", "brown", "gray", "cream",
                    "gold", "silver", "beige"
                ]
                
                # Preprocess image
                image_input = self.preprocess(image).unsqueeze(0).to(self.device)
                
                # Create text prompts
                text_prompts = [f"a photo with {color} color" for color in color_options]
                text_tokens = clip.tokenize(text_prompts).to(self.device)
                
                # Get similarities
                with torch.no_grad():
                    image_features = self.model.encode_image(image_input)
                    text_features = self.model.encode_text(text_tokens)
                    
                    # Normalize
                    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
                    
                    # Calculate similarity
                    similarity = (100.0 * image_features @ text_features.T).softmax(dim=-1)
                
                best_idx = similarity.argmax().item()
                best_color = color_options[best_idx]
                confidence = similarity[0][best_idx].item()
                
                if confidence > 0.15:
                    answer = f"{best_color.capitalize()}"
                    print(f"[CLIP VQA] Answer: {answer} (confidence: {confidence:.2f})")
                    return answer
                else:
                    answer = "I cannot determine the specific color with confidence. Please use BLIP-2 for better color analysis."
                    print(f"[CLIP VQA] Answer: {answer}")
                    return answer
            
            # Handle yes/no questions
            elif question_lower.startswith(("is ", "are ", "does ", "do ", "can ", "has ", "have ")):
                answer = "CLIP cannot answer yes/no questions reliably. Please use BLIP-2 or LLaVA for question answering."
                print(f"[CLIP VQA] Answer: {answer}")
                return answer
            
            # Handle "what" questions
            elif "what" in question_lower:
                answer = "CLIP cannot answer 'what' questions. Please use BLIP-2 or LLaVA for detailed image understanding."
                print(f"[CLIP VQA] Answer: {answer}")
                return answer
            
            # Handle "how many" questions
            elif "how many" in question_lower:
                answer = "CLIP cannot count objects. Please use BLIP-2 or LLaVA for counting questions."
                print(f"[CLIP VQA] Answer: {answer}")
                return answer
            
            else:
                answer = "CLIP is designed for image classification, not question answering. Please use BLIP-2 or LLaVA for VQA tasks."
                print(f"[CLIP VQA] Answer: {answer}")
                return answer
                
        except Exception as e:
            answer = f"Error answering question with CLIP: {str(e)}. Please use BLIP-2 or LLaVA instead."
            print(f"[CLIP VQA] Error: {answer}")
            return answer
