"""
Caption Enhancement Module

This module provides post-processing functions to improve caption quality
across all vision-language models.
"""

import re
from typing import Dict, List


class CaptionEnhancer:
    """Enhances caption quality through post-processing techniques."""
    
    def __init__(self):
        self.quality_indicators = [
            "beautiful", "detailed", "colorful", "bright", "dark", "large", "small",
            "modern", "vintage", "elegant", "simple", "complex", "interesting",
            "stunning", "amazing", "gorgeous", "magnificent", "spectacular"
        ]
        
        self.object_descriptors = [
            "tall", "short", "wide", "narrow", "round", "square", "rectangular",
            "curved", "straight", "smooth", "rough", "shiny", "matte", "glossy"
        ]
    
    def enhance_caption(self, caption: str) -> str:
        """
        Enhance a caption by:
        1. Cleaning up formatting
        2. Adding descriptive elements
        3. Improving sentence structure
        4. Removing redundancy
        """
        if not caption or caption.strip() == "":
            return "Unable to generate a description for this image."
        
        # Clean up the caption
        caption = self._clean_caption(caption)
        
        # Enhance with descriptive elements
        caption = self._add_descriptive_elements(caption)
        
        # Improve sentence structure
        caption = self._improve_sentence_structure(caption)
        
        # Remove redundancy
        caption = self._remove_redundancy(caption)
        
        return caption.strip()
    
    def _clean_caption(self, caption: str) -> str:
        """Clean up basic formatting issues."""
        # Remove extra whitespace
        caption = re.sub(r'\s+', ' ', caption.strip())
        
        # Remove common prefixes that models sometimes add
        prefixes_to_remove = [
            "This image shows",
            "The image shows",
            "In this image",
            "This is an image of",
            "The image depicts",
            "Image description:",
            "Caption:",
            "Description:",
        ]
        
        for prefix in prefixes_to_remove:
            if caption.lower().startswith(prefix.lower()):
                caption = caption[len(prefix):].strip()
                break
        
        # Ensure proper capitalization
        if caption and not caption[0].isupper():
            caption = caption[0].upper() + caption[1:]
        
        # Ensure proper ending punctuation
        if caption and not caption.endswith(('.', '!', '?')):
            caption += '.'
        
        return caption
    
    def _add_descriptive_elements(self, caption: str) -> str:
        """Add descriptive elements to make captions more engaging."""
        # Don't modify if caption is too short or already descriptive
        if len(caption.split()) < 3:
            return caption
        
        # Add descriptive words for common objects
        descriptive_mappings = {
            "person": "person",
            "people": "people",
            "man": "man",
            "woman": "woman",
            "child": "child",
            "car": "vehicle",
            "bicycle": "bicycle",
            "building": "structure",
            "house": "house",
            "tree": "tree",
            "flower": "flower",
            "food": "food item",
            "cake": "cake",
            "dog": "dog",
            "cat": "cat",
        }
        
        words = caption.lower().split()
        enhanced_words = []
        
        for word in words:
            # Remove punctuation for matching
            clean_word = re.sub(r'[^\w]', '', word)
            if clean_word in descriptive_mappings:
                enhanced_words.append(descriptive_mappings[clean_word])
            else:
                enhanced_words.append(word)
        
        return ' '.join(enhanced_words)
    
    def _improve_sentence_structure(self, caption: str) -> str:
        """Improve sentence structure and flow."""
        # Split into sentences
        sentences = re.split(r'[.!?]+', caption)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        if not sentences:
            return caption
        
        # Improve each sentence
        improved_sentences = []
        for sentence in sentences:
            if sentence:
                # Ensure proper capitalization
                sentence = sentence[0].upper() + sentence[1:] if sentence else sentence
                
                # Add descriptive connectors for multiple sentences
                if len(improved_sentences) > 0:
                    connectors = ["Additionally,", "Furthermore,", "Moreover,", "Also,"]
                    if not any(sentence.startswith(conn) for conn in connectors):
                        sentence = "Additionally, " + sentence.lower()
                
                improved_sentences.append(sentence)
        
        # Join sentences with proper punctuation
        result = '. '.join(improved_sentences)
        if not result.endswith('.'):
            result += '.'
        
        return result
    
    def _remove_redundancy(self, caption: str) -> str:
        """Remove redundant words and phrases."""
        # Common redundant phrases
        redundant_phrases = [
            "in the image",
            "in this image",
            "shown in the image",
            "visible in the image",
            "appears in the image",
            "can be seen",
            "is visible",
            "is shown",
        ]
        
        for phrase in redundant_phrases:
            caption = re.sub(r'\b' + re.escape(phrase) + r'\b', '', caption, flags=re.IGNORECASE)
        
        # Remove extra spaces
        caption = re.sub(r'\s+', ' ', caption.strip())
        
        return caption
    
    def assess_caption_quality(self, caption: str) -> Dict:
        """Assess the quality of a caption."""
        if not caption or caption.strip() == "":
            return {
                "score": 0,
                "issues": ["Empty caption"],
                "suggestions": ["Try a different model or check image quality"]
            }
        
        issues = []
        suggestions = []
        score = 5  # Start with base score
        
        # Check length
        word_count = len(caption.split())
        if word_count < 5:
            issues.append("Very short caption")
            suggestions.append("Increase max_new_tokens parameter")
            score -= 2
        elif word_count > 50:
            issues.append("Very long caption")
            suggestions.append("Consider reducing max_new_tokens")
            score -= 1
        
        # Check for descriptive elements
        has_descriptors = any(desc in caption.lower() for desc in self.quality_indicators)
        if not has_descriptors:
            suggestions.append("Caption could be more descriptive")
            score -= 1
        
        # Check for object descriptions
        has_objects = any(obj in caption.lower() for obj in self.object_descriptors)
        if not has_objects:
            suggestions.append("Add more specific object descriptions")
            score -= 1
        
        # Check for proper punctuation
        if not caption.endswith(('.', '!', '?')):
            issues.append("Missing ending punctuation")
            suggestions.append("Add proper sentence ending")
            score -= 1
        
        # Check for repetitive words
        words = caption.lower().split()
        word_freq = {}
        for word in words:
            word_freq[word] = word_freq.get(word, 0) + 1
        
        repetitive_words = [word for word, freq in word_freq.items() if freq > 2]
        if repetitive_words:
            issues.append(f"Repetitive words: {', '.join(repetitive_words)}")
            suggestions.append("Vary word choice")
            score -= 1
        
        return {
            "score": max(0, min(10, score)),
            "issues": issues,
            "suggestions": suggestions,
            "word_count": word_count,
            "has_descriptors": has_descriptors,
            "has_objects": has_objects
        }


# Global instance for easy access
caption_enhancer = CaptionEnhancer()
