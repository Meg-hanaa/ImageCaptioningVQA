# VISION

**Hallucination-aware chest X-ray report generation.** A vision-language model drafts a
radiology report; every clinical finding it mentions is then checked against the image with a
chest X-ray image-text model (BioViL-T). Findings the image does not support are flagged as
possible hallucinations and removed from a verified version of the report.

Final-year capstone project, B.Tech CSE (Data Science), VIT Vellore.

<!-- Add a screenshot of the Report tab here once you have run it with real models:
![VISION report tab](docs/report_tab.png) -->

## Why

Vision-language models write fluent radiology text, and sometimes describe findings that are
not in the image. In medicine that is the failure that matters most. VISION makes each claim
traceable to evidence instead of asking the reader to trust the whole report.

## How it works

1. **Write.** A vision-language model (Moondream2, BLIP-2, or a CLIP retrieval baseline) generates the report.
2. **Extract.** Each sentence is parsed for clinical findings using a medical vocabulary, with
   negation handling, so "no pleural effusion" is not counted as a finding.
3. **Ground.** BioViL-T scores the image against "&lt;finding&gt;" and "no &lt;finding&gt;". A finding is
   supported only if the image is closer to the positive statement.
4. **Flag.** Unsupported sentences are highlighted and dropped from the verified report.

The ground-truth report is never used at inference time. (A reference-based "oracle" filter is
available only as an upper bound for evaluation, and is labelled as such.)

## Results

Evaluated on the IU X-ray test split (last 10% of reports by patient ID; never used for training).

| Model | BLEU-4 | METEOR | CIDEr | Clinical F1 | Medical-CHAIR-i ↓ |
|---|---|---|---|---|---|
| CLIP retrieval | – | – | – | – | – |
| Moondream2 (zero-shot) | – | – | – | – | – |
| BLIP-2 Flan-T5-XL (zero-shot) | – | – | – | – | – |
| BLIP-2 + LoRA (fine-tuned) | – | – | – | – | – |
| BLIP-2 + LoRA + image-grounded check | – | – | – | – | – |

<!-- Fill in from results/comparison_table.md after running the evaluation pipeline. -->

**Medical-CHAIR** measures hallucination: CHAIR-i is the share of reports that mention at least
one finding absent from the radiologist's report; CHAIR-s is the share of mentioned findings
that are absent.

## Quick start

Requires Python 3.10 to 3.13 and, for BLIP-2, an NVIDIA GPU (6 GB is enough with 8-bit loading).

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (source .venv/bin/activate on Linux/macOS)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python scripts/run_ui.py          # opens the web interface at http://127.0.0.1:7860
```

On Windows, `setup_gpu.bat` switches an existing CPU-only environment to the CUDA build.
Models download from Hugging Face on first use.

### Data

Download the [IU X-ray dataset](https://www.kaggle.com/datasets/raddar/chest-xrays-indiana-university)
and place it as:

```
data/medical/iu/
    indiana_reports.csv
    indiana_projections.csv
    images/images_normalized/*.png
```

## Evaluation pipeline

```bash
python scripts/evaluate_all_models.py --models moondream,blip2,clip --num-samples 0   # generate + BLEU/METEOR/CIDEr
python scripts/evaluate_chair.py                                                     # Medical-CHAIR hallucination scores
python scripts/evaluate_bias.py                                                      # gender / age bias in generated text
python scripts/hallucination_mitigation.py --model blip2 --mode image                # image-grounded check
python scripts/generate_results_table.py                                             # results/comparison_table.md
```

A model that fails to load stops with the reason instead of producing placeholder captions, and
the scoring scripts refuse to score error placeholders.

## Fine-tuning (LoRA)

`scripts/train_lora_iu.py` fine-tunes BLIP-2 with LoRA adapters on the IU training split. Only the
adapter (tens of MB) is trained and saved, each epoch is scored on a validation split, and only
the best epoch is kept. Test-set patients are excluded from training automatically.

Train on a free Kaggle GPU with `kaggle/train_lora_kaggle.ipynb`, then use the adapter locally:

```bash
set BLIP2_LORA_PATH=outputs\lora_iu_blip2\best_adapter      # Windows (export ... on Linux/macOS)
python scripts/evaluate_all_models.py --models blip2
```

## Project structure

```
src/
  vlm_core_module/            model wrappers (BLIP-2, Moondream2, CLIP, BioViL-T) and ModelSelector
  evaluation_module/          NLG metrics, bias metrics, caption sanity checks
  hallucination_mitigation_module/
  knowledge_integration_module/   medical knowledge base
  user_interface_module/      Gradio app (app.py) and its logic (report_service.py)
scripts/
  evaluate_*.py               evaluation pipeline
  hallucination_mitigation.py image-grounded / oracle filtering
  train_lora_iu.py            LoRA fine-tuning
  run_ui.py                   launches the interface
kaggle/train_lora_kaggle.ipynb
results/                      evaluation outputs (JSON + markdown tables)
```

## Limitations

- BioViL-T can only verify findings it learned during pre-training; a "supported" finding is not a diagnosis.
- IU X-ray is small (about 3,900 reports), so scores have wide uncertainty.
- Finding extraction uses a hand-built vocabulary; CheXbert or RadGraph labelling would be more robust.
- Gender and age are inferred heuristically for the bias analysis (IU has no demographic columns).

**Research prototype. Not a medical device and not for clinical use.**

## Acknowledgements

IU X-ray (Demner-Fushman et al., 2016) · BLIP-2 (Li et al., 2023) · BioViL-T (Bannur et al., 2023) ·
Moondream2 (vikhyatk) · CHAIR metric (Rohrbach et al., 2018)
