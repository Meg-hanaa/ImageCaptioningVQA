# 🚀 GPU Setup Guide for VISION

This guide will help you set up GPU acceleration for your VISION project to significantly improve model performance.

## 📋 Prerequisites

### 1. Check Your Hardware
- **NVIDIA GPU** with CUDA support (GTX 1060 or better recommended)
- **GPU Memory**: At least 4GB VRAM for basic models, 8GB+ for LLaVA
- **System RAM**: 16GB+ recommended

### 2. Install NVIDIA Drivers
```bash
# Check if NVIDIA drivers are installed
nvidia-smi

# If not installed, download from: https://www.nvidia.com/drivers/
```

## 🔧 Installation Steps

### Step 1: Install CUDA-enabled PyTorch

Run the GPU installation script:
```bash
python install_gpu_support.py
```

Or install manually:
```bash
# For CUDA 12.1 (recommended)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# For CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Step 2: Verify Installation
```bash
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU count: {torch.cuda.device_count()}')"
```

### Step 3: Test GPU Integration
```bash
python test_gpu_integration.py
```

## 🎯 Performance Improvements

### Expected Speedups with GPU:
- **BLIP-2**: 3-5x faster inference
- **CLIP**: 2-3x faster inference  
- **LLaVA**: 5-10x faster inference
- **Memory**: More efficient memory usage

### Memory Requirements:
- **BLIP-2**: ~2-3GB VRAM
- **CLIP**: ~1GB VRAM
- **LLaVA**: ~6-8GB VRAM
- **Simple**: CPU only (no VRAM needed)

## 🔧 Configuration Options

### Automatic GPU Detection
The system automatically detects and uses GPU when available:
```python
from vlm_core_module.gpu_utils import get_device, is_gpu_available

device = get_device()  # Returns 'cuda' or 'cpu'
gpu_available = is_gpu_available()  # True/False
```

### Manual Device Selection
```python
from vlm_core_module.model import VLMModel

# Force CPU usage
model = VLMModel(device="cpu")

# Force GPU usage (if available)
model = VLMModel(device="cuda")
```

### Memory Management
```python
from vlm_core_module.gpu_utils import clear_gpu_cache, get_memory_info

# Clear GPU cache to free memory
clear_gpu_cache()

# Get memory usage info
memory_info = get_memory_info()
print(memory_info)
```

## 🐛 Troubleshooting

### Common Issues:

1. **"CUDA out of memory"**
   - Reduce batch size
   - Use CPU offloading for large models
   - Clear GPU cache between operations

2. **"CUDA not available"**
   - Check NVIDIA drivers: `nvidia-smi`
   - Reinstall CUDA PyTorch
   - Verify GPU compatibility

3. **Slow performance**
   - Ensure GPU is being used: check device in logs
   - Update GPU drivers
   - Check for thermal throttling

### Debug Commands:
```bash
# Check GPU status
nvidia-smi

# Check PyTorch CUDA
python -c "import torch; print(torch.cuda.is_available())"

# Test specific model
python -c "from src.vlm_core_module.model import VLMModel; model = VLMModel(); print(model._model_selector.models['blip2'].device)"
```

## 📊 Performance Monitoring

### Memory Usage:
```python
from vlm_core_module.gpu_utils import get_memory_info

info = get_memory_info()
print(f"GPU Memory: {info.get('free_gb', 0):.1f}GB free")
```

### Model Performance:
```python
import time

start = time.time()
caption = model.generate_caption(image)
end = time.time()
print(f"Inference time: {end - start:.2f}s")
```

## 🎯 Best Practices

1. **Use GPU for inference**: Models automatically use GPU when available
2. **Clear cache regularly**: Call `clear_gpu_cache()` between operations
3. **Monitor memory**: Check GPU memory usage with `nvidia-smi`
4. **Fallback gracefully**: System automatically falls back to CPU if GPU fails
5. **Batch processing**: Process multiple images together when possible

## 🔄 Switching Between CPU/GPU

The system automatically handles device selection, but you can override:

```python
# Force CPU (useful for debugging)
model = VLMModel(device="cpu")

# Force GPU (if available)
model = VLMModel(device="cuda")

# Auto-detect (default)
model = VLMModel()  # Uses GPU if available, CPU otherwise
```

## 📈 Expected Results

After GPU setup, you should see:
- ✅ Faster model loading
- ✅ Faster inference times
- ✅ Better memory efficiency
- ✅ Automatic device detection
- ✅ Graceful CPU fallback

## 🆘 Support

If you encounter issues:
1. Check the troubleshooting section above
2. Run `python test_gpu_integration.py` for diagnostics
3. Check GPU memory with `nvidia-smi`
4. Verify PyTorch CUDA installation

---

**Note**: GPU acceleration requires compatible hardware and drivers. The system will automatically fall back to CPU if GPU is not available.
