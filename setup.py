from setuptools import setup, find_packages

setup(
    name="VISION",
    version="0.1.0",
    description="Vision Language Model bias evaluation project",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "transformers>=4.30.0",
        "datasets>=2.14.0",
        "huggingface_hub>=0.16.0",
        "pillow>=9.0.0",
        "opencv-python>=4.8.0",
        "pandas>=2.0.0",
        "scikit-learn>=1.3.0",
        "pycocoevalcap>=1.2",
        "streamlit>=1.25.0",
        "gradio>=3.40.0",
        "flask>=2.3.0",
        "fastapi>=0.100.0",
        "uvicorn>=0.23.0",
        "python-multipart>=0.0.6",
        "numpy>=1.24.0",
        "tqdm>=4.65.0",
        "requests>=2.31.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "plotly>=5.15.0"
    ]
)
