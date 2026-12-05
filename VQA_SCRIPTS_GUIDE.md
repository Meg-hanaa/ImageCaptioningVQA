# VQA Scripts Usage Guide

Complete guide for VQA inference, evaluation, and testing scripts.

## 📁 Scripts Overview

### 1. **vqa_inference.py** - Inference & Batch Processing
Load trained models and answer questions about images.

### 2. **vqa_evaluation.py** - Model Evaluation
Calculate accuracy, F1 scores, and per-question-type metrics.

### 3. **vqa_testing_validation.py** - Testing & Validation
Test on sample images, evaluate on test sets, and compare models.

---

## 🚀 Quick Start

### Train a Model First
```powershell
# Train BLIP-2 on PathVQA for 3 epochs
python scripts/train_vqa.py --dataset pathvqa --data_dir data/medical --output_dir outputs/pathvqa_blip2 --num_epochs 3 --batch_size 1 --quantize_4bit
```

After training completes, you'll have checkpoints in `outputs/pathvqa_blip2/`:
- `checkpoint_epoch_1.pt`
- `checkpoint_epoch_2.pt`
- `checkpoint_epoch_3.pt`

---

## 1️⃣ VQA Inference (vqa_inference.py)

### Single Image Question Answering

```powershell
# Answer a question about a single image
python scripts/vqa_inference.py `
    --model blip2 `
    --checkpoint outputs/pathvqa_blip2/checkpoint_epoch_3.pt `
    --image path/to/image.jpg `
    --question "What organ is shown in this image?"
```

**Output:**
```
Loading blip2 model...
Device: cuda
✓ Checkpoint loaded successfully
✓ Model loaded successfully

Image: path/to/image.jpg
Question: What organ is shown in this image?
Generating answer...

Answer: liver
```

### Batch Processing Multiple Questions

**Step 1: Create a questions file (`questions.json`)**
```json
[
  {
    "image_path": "data/medical/pathvqa/images/image1.jpg",
    "question": "What is the diagnosis?",
    "ground_truth": "carcinoma"
  },
  {
    "image_path": "data/medical/pathvqa/images/image2.jpg",
    "question": "Is there inflammation?",
    "ground_truth": "yes"
  }
]
```

**Step 2: Run batch inference**
```powershell
python scripts/vqa_inference.py `
    --model blip2 `
    --checkpoint outputs/pathvqa_blip2/checkpoint_epoch_3.pt `
    --batch_file questions.json `
    --output batch_results.json
```

**Output file (`batch_results.json`):**
```json
[
  {
    "image_path": "data/medical/pathvqa/images/image1.jpg",
    "question": "What is the diagnosis?",
    "answer": "carcinoma",
    "ground_truth": "carcinoma",
    "status": "success"
  },
  {
    "image_path": "data/medical/pathvqa/images/image2.jpg",
    "question": "Is there inflammation?",
    "answer": "yes",
    "ground_truth": "yes",
    "status": "success"
  }
]
```

### Generation Parameters

```powershell
# Adjust generation quality
python scripts/vqa_inference.py `
    --model blip2 `
    --checkpoint outputs/pathvqa_blip2/checkpoint_epoch_3.pt `
    --image image.jpg `
    --question "What is shown?" `
    --max_length 128 `
    --num_beams 10
```

- `--max_length`: Maximum answer length (default: 64)
- `--num_beams`: Beam search width (higher = better quality, slower) (default: 5)

---

## 2️⃣ VQA Evaluation (vqa_evaluation.py)

### Evaluate on PathVQA Test Set

```powershell
python scripts/vqa_evaluation.py `
    --model blip2 `
    --checkpoint outputs/pathvqa_blip2/checkpoint_epoch_3.pt `
    --dataset pathvqa `
    --output eval_results.json
```

**Output:**
```
================================================================================
VQA EVALUATION REPORT
================================================================================

Total Samples: 6719
Valid Samples: 6719
Error Samples: 0

Exact Match Accuracy: 0.6245 (62.45%)
Relaxed Match Accuracy: 0.7823 (78.23%)
Average Token F1: 0.7156

────────────────────────────────────────────────────────────────────────────────
PER-QUESTION-TYPE METRICS
────────────────────────────────────────────────────────────────────────────────

OPEN:
  Count: 4528
  Exact Match: 0.5891 (58.91%)
  Avg F1: 0.6934

YES/NO:
  Count: 2191
  Exact Match: 0.6912 (69.12%)
  Avg F1: 0.7623

────────────────────────────────────────────────────────────────────────────────
ANSWER LENGTH ANALYSIS
────────────────────────────────────────────────────────────────────────────────
Predicted: 2.34 ± 1.12 tokens
Ground Truth: 2.18 ± 0.98 tokens

────────────────────────────────────────────────────────────────────────────────
SAMPLE PREDICTIONS
────────────────────────────────────────────────────────────────────────────────

✓ CORRECT EXAMPLES (first 3):

1. Q: What organ is shown?
   Pred: liver
   GT: liver

2. Q: Is there necrosis?
   Pred: yes
   GT: yes

3. Q: What type of cell is this?
   Pred: epithelial cell
   GT: epithelial cell

✗ INCORRECT EXAMPLES (first 3):

1. Q: What is the diagnosis?
   Pred: adenocarcinoma
   GT: squamous cell carcinoma
   F1: 0.3333

2. Q: What stain was used?
   Pred: h&e
   GT: hematoxylin and eosin
   F1: 0.6667

3. Q: Is inflammation present?
   Pred: no
   GT: yes
   F1: 0.0000

================================================================================

✓ Results saved to: eval_results.json
```

### Evaluate on Custom Test File

```powershell
# Use your own test file instead of dataset
python scripts/vqa_evaluation.py `
    --model blip2 `
    --checkpoint outputs/pathvqa_blip2/checkpoint_epoch_3.pt `
    --test_file my_test_questions.json `
    --output my_eval_results.json
```

### Limit Evaluation Samples (Quick Test)

```powershell
# Evaluate only first 100 samples
python scripts/vqa_evaluation.py `
    --model blip2 `
    --checkpoint outputs/pathvqa_blip2/checkpoint_epoch_3.pt `
    --dataset pathvqa `
    --max_samples 100 `
    --output quick_eval.json
```

### Metrics Explained

- **Exact Match Accuracy**: Percentage of predictions that exactly match ground truth (normalized)
- **Relaxed Match Accuracy**: Percentage where prediction contains GT or GT contains prediction
- **Token F1**: Average F1 score computed on word tokens (accounts for partial matches)
- **Per-Question-Type**: Metrics broken down by question category (open-ended, yes/no, etc.)

---

## 3️⃣ Testing & Validation (vqa_testing_validation.py)

### Quick Smoke Test

Create a test file first:
```powershell
# Generate sample test file template
python scripts/vqa_testing_validation.py --mode create_sample
```

Edit `sample_vqa_tests.json` with your images:
```json
[
  {
    "image_path": "data/medical/pathvqa/images/test_001.jpg",
    "question": "What organ is this?",
    "ground_truth": "liver"
  },
  {
    "image_path": "data/medical/pathvqa/images/test_002.jpg",
    "question": "Is there inflammation?",
    "ground_truth": "yes"
  }
]
```

Run quick test:
```powershell
python scripts/vqa_testing_validation.py `
    --mode quick_test `
    --checkpoint outputs/pathvqa_blip2/checkpoint_epoch_3.pt `
    --test_images_file sample_vqa_tests.json
```

### Validation Set Evaluation

```powershell
# Evaluate on validation set with error analysis
python scripts/vqa_testing_validation.py `
    --mode validation `
    --checkpoint outputs/pathvqa_blip2/checkpoint_epoch_3.pt `
    --dataset pathvqa `
    --max_samples 100 `
    --output validation_results.json
```

**Includes:**
- Standard metrics (accuracy, F1)
- Error analysis by question type
- Common incorrect predictions
- Worst predictions (lowest F1)

### Test Set Evaluation

```powershell
# Full test set evaluation with detailed results
python scripts/vqa_testing_validation.py `
    --mode test `
    --checkpoint outputs/pathvqa_blip2/checkpoint_epoch_3.pt `
    --dataset pathvqa `
    --output test_results.json
```

### Compare Multiple Models

```powershell
# Compare 3 different checkpoints
python scripts/vqa_testing_validation.py `
    --mode compare `
    --checkpoints outputs/pathvqa_blip2/checkpoint_epoch_1.pt outputs/pathvqa_blip2/checkpoint_epoch_2.pt outputs/pathvqa_blip2/checkpoint_epoch_3.pt `
    --model_names "Epoch 1" "Epoch 2" "Epoch 3" `
    --dataset pathvqa `
    --max_samples 100
```

**Output:**
```
================================================================================
MODEL COMPARISON
================================================================================

────────────────────────────────────────────────────────────────────────────────
Evaluating: Epoch 1
Checkpoint: outputs/pathvqa_blip2/checkpoint_epoch_1.pt
────────────────────────────────────────────────────────────────────────────────
[evaluation output...]

────────────────────────────────────────────────────────────────────────────────
Evaluating: Epoch 2
Checkpoint: outputs/pathvqa_blip2/checkpoint_epoch_2.pt
────────────────────────────────────────────────────────────────────────────────
[evaluation output...]

────────────────────────────────────────────────────────────────────────────────
Evaluating: Epoch 3
Checkpoint: outputs/pathvqa_blip2/checkpoint_epoch_3.pt
────────────────────────────────────────────────────────────────────────────────
[evaluation output...]

================================================================================
COMPARISON SUMMARY
================================================================================

   Model  Exact Match  Relaxed Match  Avg F1  Valid Samples
 Epoch 1       0.5234         0.6845  0.6512            100
 Epoch 2       0.6012         0.7456  0.6923            100
 Epoch 3       0.6245         0.7823  0.7156            100

✓ Comparison plot saved to: model_comparison_20251109_203045.png
```

---

## 📊 Complete Workflow Example

### Step 1: Train Model
```powershell
python scripts/train_vqa.py `
    --dataset pathvqa `
    --data_dir data/medical `
    --output_dir outputs/pathvqa_blip2 `
    --num_epochs 3 `
    --batch_size 1 `
    --quantize_4bit
```

### Step 2: Quick Validation
```powershell
# Quick check with 50 samples
python scripts/vqa_testing_validation.py `
    --mode validation `
    --checkpoint outputs/pathvqa_blip2/checkpoint_epoch_3.pt `
    --dataset pathvqa `
    --max_samples 50
```

### Step 3: Full Test Evaluation
```powershell
python scripts/vqa_evaluation.py `
    --model blip2 `
    --checkpoint outputs/pathvqa_blip2/checkpoint_epoch_3.pt `
    --dataset pathvqa `
    --output final_evaluation.json
```

### Step 4: Compare All Epochs
```powershell
python scripts/vqa_testing_validation.py `
    --mode compare `
    --checkpoints outputs/pathvqa_blip2/checkpoint_epoch_1.pt outputs/pathvqa_blip2/checkpoint_epoch_2.pt outputs/pathvqa_blip2/checkpoint_epoch_3.pt `
    --model_names "Epoch 1" "Epoch 2" "Epoch 3" `
    --dataset pathvqa `
    --max_samples 200
```

### Step 5: Use Best Model for Inference
```powershell
# Based on comparison, use best checkpoint for production
python scripts/vqa_inference.py `
    --model blip2 `
    --checkpoint outputs/pathvqa_blip2/checkpoint_epoch_3.pt `
    --batch_file production_questions.json `
    --output production_answers.json
```

---

## 🎯 Tips & Best Practices

### Training
- Start with 1 epoch to verify everything works
- Use `--quantize_4bit` to reduce memory usage
- Monitor training loss to check for convergence

### Evaluation
- Use `--max_samples` for quick testing during development
- Run full evaluation on all test samples for final metrics
- Check per-question-type metrics to identify weaknesses

### Inference
- Use `num_beams=1` for fast inference
- Use `num_beams=10` for high-quality answers
- Batch processing is much faster than single image loops

### Checkpoints
- Keep all epoch checkpoints for comparison
- Best checkpoint might not be the last one (check validation metrics)
- Save evaluation results with checkpoint name for tracking

---

## 🐛 Troubleshooting

### CUDA Out of Memory
```powershell
# Use 4-bit quantization
--quantize_4bit

# Reduce batch size
--batch_size 1

# Use CPU (slow)
# Model will auto-detect if CUDA unavailable
```

### Dataset Not Found
```powershell
# PathVQA, VQA v2, OK-VQA auto-download from HuggingFace
# First run will download and cache the dataset

# For VQA-RAD, download manually and place in:
# data/medical/vqa_rad/
#   ├── train.json
#   ├── validation.json
#   └── images/
```

### Checkpoint Not Loading
```powershell
# Make sure checkpoint file exists
dir outputs\pathvqa_blip2\

# Use full path if relative path doesn't work
--checkpoint C:\Users\Meghana\VISION\outputs\pathvqa_blip2\checkpoint_epoch_3.pt
```

---

## 📝 Output Files

### Inference Output (JSON)
```json
[
  {
    "image_path": "image.jpg",
    "question": "What is this?",
    "answer": "liver",
    "ground_truth": "liver",
    "status": "success"
  }
]
```

### Evaluation Output (JSON)
```json
{
  "metrics": {
    "total_samples": 6719,
    "exact_match_accuracy": 0.6245,
    "average_token_f1": 0.7156,
    "per_question_type": {...}
  },
  "results": [...]
}
```

### Comparison Output
- JSON file with detailed results
- PNG plot showing metric comparison
- Console table with summary

---

## 🚀 Next Steps

1. **Train on multiple datasets** - Try VQA v2, OK-VQA
2. **Fine-tune hyperparameters** - Adjust learning rate, epochs
3. **Ensemble models** - Combine predictions from multiple checkpoints
4. **Deploy best model** - Integrate into web app (Gradio UI exists in `scripts/run_ui.py`)
5. **Continuous evaluation** - Set up automated testing pipeline

---

## 📚 Related Files

- Training: `scripts/train_vqa.py`
- Inference: `scripts/vqa_inference.py`
- Evaluation: `scripts/vqa_evaluation.py`
- Testing: `scripts/vqa_testing_validation.py`
- Web UI: `scripts/run_ui.py`
- Model code: `src/vlm_core_module/blip2.py`

---

**Happy VQA Training! 🎉**
