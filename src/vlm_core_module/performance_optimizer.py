"""
Performance Optimizer for VISION

This module provides optimizations for faster model inference and loading.
"""

import torch
import time
import logging
from typing import Dict, Any, Optional
from .gpu_utils import is_gpu_available, clear_gpu_cache, get_memory_info

logger = logging.getLogger(__name__)

class PerformanceOptimizer:
    """Optimizes model performance for faster inference."""
    
    def __init__(self):
        self.gpu_available = is_gpu_available()
        self.optimization_applied = False
        
    def optimize_model_loading(self, model_name: str) -> Dict[str, Any]:
        """Apply optimizations for faster model loading."""
        optimizations = {
            'use_fast_tokenizer': True,
            'low_cpu_mem_usage': True,
            'torch_dtype': torch.float16 if self.gpu_available else torch.float32,
        }
        
        # Model-specific optimizations
        if 'blip2' in model_name.lower():
            optimizations.update({
                'device_map': 'auto' if self.gpu_available else None,
                'torch_dtype': torch.float16 if self.gpu_available else torch.float32,
            })
        elif 'llava' in model_name.lower():
            optimizations.update({
                'device_map': 'auto' if self.gpu_available else None,
                'torch_dtype': torch.float16 if self.gpu_available else torch.float32,
                'low_cpu_mem_usage': True,
            })
        elif 'clip' in model_name.lower():
            optimizations.update({
                'torch_dtype': torch.float16 if self.gpu_available else torch.float32,
            })
        
        return optimizations
    
    def optimize_inference(self, model_name: str) -> Dict[str, Any]:
        """Apply optimizations for faster inference."""
        optimizations: Dict[str, Any] = {
            'do_sample': False,  # Use greedy decoding for speed
            'early_stopping': True,
            'use_cache': True,
        }
        
        # Model-specific inference optimizations
        if 'blip2' in model_name.lower():
            optimizations.update({
                'max_new_tokens': 150,  # Allow detailed captions
                'num_beams': 5,  # Use beam search for quality
                'temperature': 1.0,
                'top_p': 1.0,
                'do_sample': False,  # Deterministic for consistency
            })
        elif 'llava' in model_name.lower():
            optimizations.update({
                'max_new_tokens': 100,
                'num_beams': 1,  # Use greedy decoding for speed
                'temperature': 1.0,
                'top_p': 1.0,
            })
        elif 'clip' in model_name.lower():
            # CLIP doesn't use these parameters
            pass
        
        return optimizations
    
    def enable_torch_optimizations(self):
        """Enable PyTorch optimizations for better performance."""
        if self.optimization_applied:
            return
        
        # Enable optimizations
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        
        # Enable memory optimizations
        if self.gpu_available:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        
        # Set memory allocation strategy
        if self.gpu_available:
            try:
                torch.cuda.set_per_process_memory_fraction(0.9)
            except Exception as e:
                logger.warning(f"Could not set memory fraction: {e}")
        
        self.optimization_applied = True
        logger.info("PyTorch optimizations enabled")
    
    def optimize_memory_usage(self):
        """Optimize memory usage for better performance."""
        if self.gpu_available:
            # Clear cache
            clear_gpu_cache()
            
            # Set memory growth
            try:
                torch.cuda.empty_cache()
            except Exception as e:
                logger.warning(f"Could not clear GPU cache: {e}")
    
    def get_performance_tips(self, model_name: str) -> Dict[str, list[str]]:
        """Get performance tips for specific models."""
        tips: Dict[str, list[str]] = {
            'general': [
                "Use GPU when available for 3-10x speedup",
                "Models are cached after first load - subsequent calls are faster",
                "Use smaller max_new_tokens for faster generation",
                "Close other GPU applications to free memory"
            ]
        }
        
        if 'llava' in model_name.lower():
            tips['llava'] = [
                "LLaVA requires 8GB+ GPU memory - use CPU if insufficient",
                "Consider using smaller LLaVA models for better performance",
                "Use greedy decoding (num_beams=1) for faster inference"
            ]
        elif 'blip2' in model_name.lower():
            tips['blip2'] = [
                "BLIP-2 works well with 4GB+ GPU memory",
                "Use shorter prompts for faster generation",
                "Consider reducing max_new_tokens for speed"
            ]
        elif 'clip' in model_name.lower():
            tips['clip'] = [
                "CLIP is very fast and works well on both CPU and GPU",
                "CLIP uses template-based generation - very efficient"
            ]
        
        return tips

# Global performance optimizer instance
performance_optimizer = PerformanceOptimizer()

def optimize_model_loading(model_name: str) -> Dict[str, Any]:
    """Get optimizations for model loading."""
    return performance_optimizer.optimize_model_loading(model_name)

def optimize_inference(model_name: str) -> Dict[str, Any]:
    """Get optimizations for inference."""
    return performance_optimizer.optimize_inference(model_name)

def enable_torch_optimizations():
    """Enable PyTorch optimizations."""
    performance_optimizer.enable_torch_optimizations()

def optimize_memory_usage():
    """Optimize memory usage."""
    performance_optimizer.optimize_memory_usage()

def get_performance_tips(model_name: str) -> Dict[str, list[str]]:
    """Get performance tips for a model."""
    return performance_optimizer.get_performance_tips(model_name)
