# Vision-Language Model Scaffold

Modular VLM system scaffold with hallucination mitigation, knowledge integration, bias-aware evaluation, and a minimal Gradio UI.

## Setup

1. Create env and install deps (adjust CUDA index-url as needed):

```
conda create -n vlm python=3.10 -y
conda activate vlm
pip install -r requirements.txt
```

## Run UI

```
python scripts/run_ui.py
```

## Datasets (priority per your plan)

- Captioning baseline & eval: MS COCO, Flickr8k/30k
- Knowledge grounding: KnowCap, OK-VQA, Conceptual Captions
- Detailed reasoning & fusion: Visual Genome
- Accessibility robustness: VizWiz
- Bias evaluation: bias-focused splits/datasets

Helpers:

```
python scripts/download_datasets.py
```

Place downloaded data under `data/` as instructed by the script.

## Modules

- `src/data_preprocessing_module`: processors and dataset loaders
- `src/vlm_core_module`: `VLMModel` wrapper
- `src/hallucination_mitigation_module`: inference-time filters
- `src/knowledge_integration_module`: retrieval/validation
- `src/evaluation_module`: evaluator orchestrator
- `src/training_module`: trainer (TBD)
- `src/user_interface_module`: Gradio app

## Next steps

- Implement dataset-specific loaders and evaluation harness
- Add parameter-light hallucination mitigation hooks and retrieval
- Integrate BLIP-2/LLaVA checkpoints via Transformers

