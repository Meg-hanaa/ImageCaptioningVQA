# Simple image analyzer using only PIL (no downloads needed)

from PIL import Image
import random


class SimpleImageAnalyzer:
    def __init__(self):
        # Pre-defined descriptions for common image types
        self.descriptions = [
            "A beautiful image with vibrant colors and interesting composition.",
            "This image shows a well-composed scene with good lighting and detail.",
            "An engaging photograph with nice visual elements and color balance.",
            "A striking image that captures attention with its visual appeal.",
            "This picture displays interesting subject matter with good photographic quality.",
            "An attractive image with pleasing colors and composition.",
            "A well-shot photograph with clear details and visual interest.",
            "This image presents an appealing scene with good visual balance."
        ]

    def analyze_image(self, image: Image.Image) -> dict:
        """Basic image analysis using only PIL"""
        width, height = image.size
        mode = image.mode
        
        # Determine orientation
        if width > height * 1.2:
            orientation = "landscape"
        elif height > width * 1.2:
            orientation = "portrait"
        else:
            orientation = "square"
        
        # Basic color analysis
        if mode == "RGB":
            color_type = "color"
        elif mode == "L":
            color_type = "black and white"
        else:
            color_type = "specialized color"
        
        return {
            "width": width,
            "height": height,
            "orientation": orientation,
            "color_type": color_type,
            "mode": mode
        }

    def generate_caption(self, image: Image.Image, **kwargs) -> str:
        """Generate a descriptive caption"""
        # Accept but ignore generation kwargs for compatibility
        analysis = self.analyze_image(image)
        
        # Create a descriptive caption
        caption = f"A {analysis['orientation']} {analysis['color_type']} image "
        caption += f"with dimensions {analysis['width']}x{analysis['height']} pixels. "
        caption += random.choice(self.descriptions)
        
        return caption

    def answer_question(self, image: Image.Image, question: str) -> str:
        """Answer questions about the image"""
        analysis = self.analyze_image(image)
        question_lower = question.lower()
        
        if "size" in question_lower or "dimension" in question_lower:
            return f"The image is {analysis['width']}x{analysis['height']} pixels in {analysis['orientation']} format."
        
        elif "color" in question_lower or "colour" in question_lower:
            # Simple Analyzer cannot identify objects, so give honest answer
            return f"I cannot identify specific objects or their colors. This is a {analysis['color_type']} image. Please use BLIP-2 or LLaVA for detailed color analysis."
        
        elif "what" in question_lower or "how many" in question_lower or "where" in question_lower:
            return f"I cannot identify objects or answer content questions. Please use BLIP-2 or LLaVA for detailed image understanding."
        
        else:
            return f"Simple Analyzer can only provide basic image properties (size, format). For content questions, please use BLIP-2 or LLaVA models."
