# Caption Generation Fixes Applied

## Date: October 18, 2025

### Issues Fixed

#### 1. BLIP-2 Empty Captions
**Problem**: BLIP-2 was generating empty captions
**Root Cause**: BLIP-2 captioning model was receiving text prompts, but it's an unconditional captioning model that should only receive images
**Fix**: Removed text prompt from processor input in `src/vlm_core_module/blip2.py`
- Changed from: `self._processor(images=image, text=prompt_text, return_tensors="pt")`
- Changed to: `self._processor(images=image, return_tensors="pt")`

#### 2. GPU Not Being Used
**Problem**: Models were loading on CPU despite GPU being available
**Root Cause**: BLIP-2 was overriding the device selection from gpu_utils
**Fix**: Removed device override in `src/vlm_core_module/blip2.py` line 65
- Removed: `self.device = "cuda" if torch.cuda.is_available() else "cpu"`
- Now uses device from gpu_utils passed in __init__

#### 3. GPU Detection Logging
**Problem**: Hard to debug why GPU wasn't being used
**Fix**: Added detailed logging to `src/vlm_core_module/gpu_utils.py`
- Now prints GPU detection status, device name, and memory info
- Added error handling for GPU detection failures

#### 4. Simple Analyzer Kwargs Error
**Problem**: Simple analyzer was receiving generation parameters it didn't support
**Fix**: Updated `src/vlm_core_module/simple_analyzer.py` to accept and ignore kwargs
- Changed signature from: `generate_caption(self, image: Image.Image)`
- Changed to: `generate_caption(self, image: Image.Image, **kwargs)`

### Previous Patches (Already Applied)

#### Patch 1: BLIP-2 dtype/device_map Fix
- GPU: Uses `torch.float16` with `device_map="auto"`
- CPU: Uses `torch.float32` without device_map

#### Patch 2: Caption Post-Processing
- All captions now enhanced via `caption_enhancer.enhance_caption()`
- Improves formatting, capitalization, punctuation, and descriptiveness

#### Patch 3: LLaVA Cleanup
- Fixed prompt stripping to extract only assistant's response
- Added `self.model.eval()` after model load

### Testing Instructions

1. Restart the application: `python scripts\run_ui.py`
2. Watch for GPU detection messages in console:
   - Should see: `[GPU_UTILS] ✅ Using GPU: NVIDIA GeForce RTX 4050 Laptop GPU (6.0 GB)`
3. Upload the cake image
4. Select BLIP-2 model
5. Click "Generate Caption"
6. Expected: Detailed caption about a multi-tier wedding/celebration cake with flowers and decorations

### Expected Console Output

```
[GPU_UTILS] CUDA available: True
[GPU_UTILS] GPU: NVIDIA GeForce RTX 4050 Laptop GPU
[GPU_UTILS] GPU Memory: 6.0 GB
[GPU_UTILS] ✅ Using GPU: NVIDIA GeForce RTX 4050 Laptop GPU (6.0 GB)
✅ BLIP-2 loaded successfully
--- [BLIP-2] Using device: cuda (gpu_available: True)
--- [BLIP-2] Processing image for captioning...
--- [BLIP-2] Generating tokens...
--- [BLIP-2] Generated caption: [detailed caption about the cake]
```

### Known Limitations

- **CLIP**: Still uses template-based composition, not a true captioning model. Results will be less detailed than BLIP-2/LLaVA.
- **LLaVA**: Very large model (~13GB), requires significant GPU memory. May be slow on 6GB GPU.
- **Simple Analyzer**: Fallback only, provides generic descriptions based on image properties.

### Recommended Model Priority

1. **BLIP-2** - Best balance of quality and speed for your GPU
2. **LLaVA** - Highest quality but slower and memory-intensive
3. **CLIP** - Fast but template-based, less detailed
4. **Simple Analyzer** - Fallback only, no AI analysis
