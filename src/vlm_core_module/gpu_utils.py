"""
GPU Utilities for VISION

This module provides GPU detection, memory management, and device selection utilities
for optimal performance across different hardware configurations.
"""

import torch
import gc
from typing import Optional, Tuple, Dict, Any
import logging

logger = logging.getLogger(__name__)

class GPUManager:
    """Manages GPU resources and device selection for VISION models."""
    
    def __init__(self):
        self.device = self._get_optimal_device()
        self.gpu_available = torch.cuda.is_available()
        self.gpu_memory = self._get_gpu_memory_info() if self.gpu_available else None
        
    def _get_optimal_device(self) -> str:
        """Determine the best device to use (GPU or CPU)."""
        try:
            if torch.cuda.is_available():
                # Check GPU memory availability
                gpu_memory = torch.cuda.get_device_properties(0).total_memory
                gpu_memory_gb = gpu_memory / (1024**3)
                
                print(f"[GPU_UTILS] CUDA available: {torch.cuda.is_available()}")
                print(f"[GPU_UTILS] GPU: {torch.cuda.get_device_name(0)}")
                print(f"[GPU_UTILS] GPU Memory: {gpu_memory_gb:.1f} GB")
                
                # Require at least 4GB GPU memory for large models
                if gpu_memory_gb >= 4:
                    print(f"[GPU_UTILS] ✅ Using GPU: {torch.cuda.get_device_name(0)} ({gpu_memory_gb:.1f} GB)")
                    logger.info(f"Using GPU: {torch.cuda.get_device_name(0)} ({gpu_memory_gb:.1f} GB)")
                    return "cuda"
                else:
                    print(f"[GPU_UTILS] ⚠️ GPU memory too low ({gpu_memory_gb:.1f} GB). Using CPU instead.")
                    logger.warning(f"GPU memory too low ({gpu_memory_gb:.1f} GB). Using CPU instead.")
                    return "cpu"
            else:
                print("[GPU_UTILS] CUDA not available. Using CPU.")
                logger.info("CUDA not available. Using CPU.")
                return "cpu"
        except Exception as e:
            print(f"[GPU_UTILS] Error detecting GPU: {e}. Falling back to CPU.")
            logger.error(f"Error detecting GPU: {e}")
            return "cpu"
    
    def _get_gpu_memory_info(self) -> Optional[Dict[str, float]]:
        """Get GPU memory information."""
        if not torch.cuda.is_available():
            return None
        
        try:
            total_memory = torch.cuda.get_device_properties(0).total_memory
            allocated_memory = torch.cuda.memory_allocated(0)
            cached_memory = torch.cuda.memory_reserved(0)
            
            return {
                "total_gb": total_memory / (1024**3),
                "allocated_gb": allocated_memory / (1024**3),
                "cached_gb": cached_memory / (1024**3),
                "free_gb": (total_memory - allocated_memory) / (1024**3)
            }
        except Exception as e:
            logger.warning(f"Could not get GPU memory info: {e}")
            return None
    
    def get_device(self) -> str:
        """Get the current device."""
        return self.device
    
    def is_gpu_available(self) -> bool:
        """Check if GPU is available and usable."""
        return self.gpu_available and self.device == "cuda"
    
    def get_memory_info(self) -> Dict[str, Any]:
        """Get current memory usage information."""
        info = {"device": self.device, "gpu_available": self.gpu_available}
        
        if self.gpu_available and self.device == "cuda":
            info.update(self._get_gpu_memory_info() or {})
        
        return info
    
    def clear_cache(self):
        """Clear GPU cache to free memory."""
        if self.gpu_available and self.device == "cuda":
            torch.cuda.empty_cache()
            gc.collect()
            logger.debug("GPU cache cleared")
    
    def get_model_device_map(self, model_size_gb: float = 7.0) -> Optional[str]:
        """Get device map configuration for large models."""
        if not self.gpu_available:
            return None
        
        gpu_memory = self._get_gpu_memory_info()
        if not gpu_memory:
            return None
        
        # If model is too large for GPU memory, use CPU offloading
        if gpu_memory["free_gb"] < model_size_gb:
            logger.info(f"Model too large for GPU memory. Using CPU offloading.")
            return "auto"  # Let accelerate handle device placement
        
        return None
    
    def optimize_for_inference(self):
        """Optimize GPU settings for inference."""
        if self.gpu_available and self.device == "cuda":
            # Enable optimizations
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.deterministic = False
            
            # Set memory growth to avoid OOM
            try:
                torch.cuda.set_per_process_memory_fraction(0.9)
            except Exception as e:
                logger.warning(f"Could not set memory fraction: {e}")
    
    def get_optimal_batch_size(self, model_name: str) -> int:
        """Get optimal batch size based on model and GPU memory."""
        if not self.is_gpu_available():
            return 1
        
        gpu_memory = self._get_gpu_memory_info()
        if not gpu_memory:
            return 1
        
        free_memory_gb = gpu_memory["free_gb"]
        
        # Model-specific batch size recommendations
        if "llava" in model_name.lower():
            if free_memory_gb >= 16:
                return 2
            elif free_memory_gb >= 8:
                return 1
            else:
                return 1
        elif "blip2" in model_name.lower():
            if free_memory_gb >= 8:
                return 4
            elif free_memory_gb >= 4:
                return 2
            else:
                return 1
        else:
            return 1

# Global GPU manager instance
gpu_manager = GPUManager()

def get_device() -> str:
    """Get the optimal device for model inference."""
    return gpu_manager.get_device()

def is_gpu_available() -> bool:
    """Check if GPU is available."""
    return gpu_manager.is_gpu_available()

def clear_gpu_cache():
    """Clear GPU cache to free memory."""
    gpu_manager.clear_cache()

def get_memory_info() -> Dict[str, Any]:
    """Get current memory usage information."""
    return gpu_manager.get_memory_info()

def optimize_for_inference():
    """Optimize GPU settings for inference."""
    gpu_manager.optimize_for_inference()

def get_optimal_batch_size(model_name: str) -> int:
    """Get optimal batch size for the model."""
    return gpu_manager.get_optimal_batch_size(model_name)
