@echo off
REM Switch the VISION .venv from CPU-only PyTorch to the CUDA (GPU) build.
REM Your .venv currently has torch 2.11.0+cpu plus a mismatched torchaudio 2.6.0+cu124,
REM so every model runs on the CPU (LLaVA took 1h44m for one answer in blip2.log).
cd /d "%~dp0"

echo Checking for an NVIDIA GPU...
nvidia-smi >nul 2>&1 || (echo ERROR: nvidia-smi not found. Install/update the NVIDIA driver first. & pause & exit /b 1)

echo Removing CPU-only / mismatched PyTorch packages...
".venv\Scripts\python.exe" -m pip uninstall -y torch torchvision torchaudio

echo Installing CUDA 12.6 PyTorch (about 2.5 GB download)...
".venv\Scripts\python.exe" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126 || (echo ERROR: PyTorch install failed. & pause & exit /b 1)

echo Installing the rest of the requirements...
".venv\Scripts\python.exe" -m pip install -r requirements.txt

echo.
".venv\Scripts\python.exe" -c "import torch; ok=torch.cuda.is_available(); print(\"torch\", torch.__version__, \"| CUDA available:\", ok); print(\"GPU:\", torch.cuda.get_device_name(0) if ok else \"NONE - check the NVIDIA driver\")"
pause
