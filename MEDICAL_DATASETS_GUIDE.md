# Medical Imaging Datasets Guide

## Overview

This guide covers downloading and using medical imaging datasets for:
- **Image Captioning**: IU X-Ray, PadChest, CheXpert, NIH ChestX-ray14
- **Visual Question Answering (VQA)**: PathVQA, MedPix

## Quick Start

```powershell
# Run the download helper script
python scripts\download_medical_datasets.py
```

---

## Image Captioning Datasets

### 1. IU X-Ray Dataset ⭐ (Recommended for Starting)

**Overview**:
- 7,470 chest X-ray images
- 3,955 radiology reports
- Frontal and lateral views
- **Size**: ~5 GB

**Why use it**:
- ✅ Smaller size - good for testing
- ✅ High-quality reports with findings and impressions
- ✅ Well-structured for caption generation
- ✅ Commonly used benchmark

**Download**:
1. Visit: https://openi.nlm.nih.gov/faq
2. Scroll to "How can I download a large set of images?"
3. Use their bulk download tool
4. Extract to: `data/medical/iu_xray/`

**Structure**:
```
data/medical/iu_xray/
├── images/
│   ├── CXR1_1_IM-0001-3001.png
│   ├── CXR1_1_IM-0001-4001.png
│   └── ...
└── reports/
    ├── 1.xml
    ├── 2.xml
    └── ...
```

**Use Case**:
- Training caption generation models
- Evaluating medical image captioning
- Baseline for chest X-ray understanding

---

### 2. PadChest Dataset

**Overview**:
- 160,000+ chest X-ray images
- 27 different positions
- 174 radiographic findings
- 19 differential diagnoses
- **Size**: ~1 TB (very large!)

**Why use it**:
- ✅ Largest publicly available chest X-ray dataset
- ✅ Mix of structured labels + natural language
- ✅ Diverse patient population
- ✅ Multiple view positions

**Download**:
1. Visit: http://bimcv.cipf.es/bimcv-projects/padchest/
2. Register for access (requires institutional email)
3. Download dataset (WARNING: ~1TB)
4. Extract to: `data/medical/padchest/`

**Alternative - Subset**:
For testing, download just the labels CSV and first 1000 images:
```bash
# Download labels only (~50MB)
wget http://bimcv.cipf.es/bimcv-projects/padchest/PADCHEST_chest_x_ray_images_labels_160K_01.02.19.csv
```

**Structure**:
```
data/medical/padchest/
├── images/
│   ├── 0/
│   ├── 1/
│   └── ...
└── PADCHEST_chest_x_ray_images_labels_160K_01.02.19.csv
```

**Use Case**:
- Large-scale training
- Bias evaluation (diverse labels)
- Multi-task learning (classification + captioning)

---

### 3. CheXpert Dataset

**Overview**:
- 224,316 chest X-rays
- 65,240 patients
- 14 disease observations
- Uncertainty labels (positive, negative, uncertain)
- **Size**: ~440 GB (full) or ~11 GB (small)

**Why use it**:
- ✅ Large-scale training set
- ✅ Uncertainty labels for robust training
- ✅ Good for disease-specific captioning
- ✅ Stanford benchmark dataset

**Download**:
1. Visit: https://stanfordmlgroup.github.io/competitions/chexpert/
2. Register with institutional email
3. Choose version:
   - **CheXpert Full** (~440GB): Complete dataset
   - **CheXpert Small** (~11GB): Downsampled (320x320)
4. Extract to: `data/medical/chexpert/`

**Recommendation**: Start with CheXpert Small for testing

**Structure**:
```
data/medical/chexpert/
├── train/
│   ├── patient00001/
│   │   ├── study1/
│   │   │   ├── view1_frontal.jpg
│   │   │   └── view2_lateral.jpg
│   └── ...
├── valid/
├── train.csv
└── valid.csv
```

**Use Case**:
- Disease classification
- Clinical correctness in captions
- Multi-label learning

---

### 4. NIH ChestX-ray14 Dataset

**Overview**:
- 112,120 frontal-view X-rays
- 30,805 unique patients
- 14 disease labels
- Bounding boxes for some diseases
- **Size**: ~42 GB per file (12 files = ~500 GB total)

**Why use it**:
- ✅ Large dataset for disease grounding
- ✅ Bounding box annotations
- ✅ Good for adding clinical correctness
- ✅ Widely used benchmark

**Download**:
1. Visit: https://nihcc.app.box.com/v/ChestXray-NIHCC
2. Download all 12 image archives:
   - images_001.tar.gz through images_012.tar.gz
3. Download metadata:
   - Data_Entry_2017.csv
   - BBox_List_2017.csv
4. Extract to: `data/medical/nih_chestxray14/`

**Download Script** (Linux/Mac):
```bash
cd data/medical/nih_chestxray14

# Download images (takes several hours)
for i in {001..012}; do
    wget https://nihcc.app.box.com/shared/static/[link] -O images_${i}.tar.gz
    tar -xzf images_${i}.tar.gz
done
```

**Structure**:
```
data/medical/nih_chestxray14/
├── images/
│   ├── 00000001_000.png
│   ├── 00000001_001.png
│   └── ...
├── Data_Entry_2017.csv
└── BBox_List_2017.csv
```

**Use Case**:
- Disease detection
- Grounding captions to specific regions
- Clinical validation

---

## VQA Datasets

### 5. PathVQA Dataset ⭐ (Recommended for Medical VQA)

**Overview**:
- 32,799 questions
- 4,998 pathology images
- Open-ended and yes/no questions
- Covers various pathology topics
- **Size**: ~2 GB

**Why use it**:
- ✅ Specifically designed for medical VQA
- ✅ Diverse question types
- ✅ Pathology focus (different from X-rays)
- ✅ Manageable size

**Download**:
1. Visit: https://github.com/UCSD-AI4H/PathVQA
2. Download images from Google Drive:
   ```bash
   pip install gdown
   gdown 1qVrpKMJqLDpXEYkEHXvqKVAtQvcSGPfY
   unzip pathvqa_images.zip
   ```
3. Clone repo for QA pairs:
   ```bash
   git clone https://github.com/UCSD-AI4H/PathVQA.git
   ```
4. Organize in: `data/medical/pathvqa/`

**Structure**:
```
data/medical/pathvqa/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── qas/
    ├── train_qa.json
    ├── val_qa.json
    └── test_qa.json
```

**Question Types**:
- Yes/No: "Is this a malignant tumor?"
- Open-ended: "What type of tissue is shown?"
- Counting: "How many cells are visible?"

**Use Case**:
- Training medical VQA models
- Evaluating question-answering capabilities
- Pathology understanding

---

### 6. MedPix Database

**Overview**:
- 59,000+ medical images
- Multiple modalities (X-ray, CT, MRI, Ultrasound)
- Clinical cases with diagnoses
- Case reports and teaching points
- **Size**: Varies (download by case)

**Why use it**:
- ✅ Multi-modal (not just X-rays)
- ✅ Rich clinical context
- ✅ Teaching cases with detailed descriptions
- ✅ Diverse pathologies

**Download**:

**Option 1 - Web Interface** (Small scale):
1. Visit: https://medpix.nlm.nih.gov/home
2. Search for specific cases
3. Download individual cases
4. Save to: `data/medical/medpix/`

**Option 2 - API Access** (Recommended for bulk):
1. Register at: https://medpix.nlm.nih.gov/home
2. Request API access
3. Use API to download cases programmatically

**Option 3 - Research Dataset**:
1. Email: medpix@mail.nih.gov
2. Request bulk download for research
3. Provide research proposal

**Structure**:
```
data/medical/medpix/
├── cases/
│   ├── case_001/
│   │   ├── images/
│   │   │   ├── image_001.jpg
│   │   │   └── ...
│   │   └── metadata.json
│   └── ...
└── index.csv
```

**Use Case**:
- Multi-modal VQA
- Clinical case understanding
- Diagnosis prediction

---

## Dataset Comparison

### Image Captioning

| Dataset | Size | Images | Reports | Best For |
|---------|------|--------|---------|----------|
| **IU X-Ray** ⭐ | 5 GB | 7,470 | ✅ Yes | Starting point, testing |
| **PadChest** | 1 TB | 160,000+ | ✅ Mixed | Large-scale, bias eval |
| **CheXpert** | 11-440 GB | 224,316 | ❌ Labels only | Disease classification |
| **NIH ChestX-ray14** | 500 GB | 112,120 | ❌ Labels only | Disease grounding |

### VQA

| Dataset | Size | Images | Questions | Best For |
|---------|------|--------|-----------|----------|
| **PathVQA** ⭐ | 2 GB | 4,998 | 32,799 | Medical VQA training |
| **MedPix** | Varies | 59,000+ | ❌ No | Clinical cases, multi-modal |

---

## Recommended Download Order

### For Testing/Development:
1. **IU X-Ray** (5 GB) - Small, manageable, good captions
2. **PathVQA** (2 GB) - Medical VQA benchmark
3. **CheXpert Small** (11 GB) - Disease labels

### For Production/Research:
1. **IU X-Ray** (5 GB) - Baseline
2. **PathVQA** (2 GB) - VQA evaluation
3. **CheXpert Full** (440 GB) - Large-scale training
4. **PadChest** (1 TB) - Comprehensive training
5. **NIH ChestX-ray14** (500 GB) - Disease grounding

---

## Storage Requirements

| Configuration | Total Size | Datasets |
|---------------|------------|----------|
| **Minimal** | ~20 GB | IU X-Ray + PathVQA + CheXpert Small |
| **Standard** | ~500 GB | Above + CheXpert Full + NIH ChestX-ray14 |
| **Complete** | ~2 TB | All datasets |

---

## Legal & Ethical Considerations

### ⚠️ Important Notes:

1. **Registration Required**: Most datasets require institutional email
2. **Terms of Use**: Read and comply with dataset licenses
3. **HIPAA Compliance**: Data is de-identified but still sensitive
4. **Research Only**: Most datasets are for research purposes only
5. **No Clinical Use**: Models trained on these cannot be used clinically without FDA approval
6. **Citation Required**: Cite datasets in publications

### Citations:

**IU X-Ray**:
```
Demner-Fushman et al. "Preparing a collection of radiology examinations for distribution and retrieval." JAMIA 2016.
```

**PadChest**:
```
Bustos et al. "PadChest: A large chest x-ray image database with multi-label annotated reports." Medical Image Analysis 2020.
```

**CheXpert**:
```
Irvin et al. "CheXpert: A Large Chest Radiograph Dataset with Uncertainty Labels and Expert Comparison." AAAI 2019.
```

**NIH ChestX-ray14**:
```
Wang et al. "ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases." CVPR 2017.
```

**PathVQA**:
```
He et al. "PathVQA: 30000+ Questions for Medical Visual Question Answering." arXiv 2020.
```

---

## Next Steps

### 1. Run Download Script
```powershell
python scripts\download_medical_datasets.py
```

### 2. Follow Manual Instructions
Each dataset will provide specific download instructions

### 3. Verify Downloads
Check that datasets are properly extracted and organized

### 4. Update Config
Update your training scripts with dataset paths

### 5. Start Small
Begin with IU X-Ray and PathVQA before downloading larger datasets

---

## Troubleshooting

### Download Issues:
- **Slow downloads**: Use download managers (aria2, wget)
- **Interrupted downloads**: Resume with `wget -c` or `curl -C -`
- **Access denied**: Ensure registration is complete

### Storage Issues:
- **Not enough space**: Start with smaller datasets
- **Slow extraction**: Use SSD for faster extraction
- **Corrupted files**: Verify checksums if provided

### Dataset Issues:
- **Missing files**: Check dataset documentation
- **Format issues**: Refer to dataset GitHub/documentation
- **License questions**: Contact dataset maintainers

---

## Support

For dataset-specific issues, contact:
- **IU X-Ray**: https://openi.nlm.nih.gov/faq
- **PadChest**: bimcv@cipf.es
- **CheXpert**: chexpert@cs.stanford.edu
- **NIH ChestX-ray14**: https://nihcc.app.box.com/v/ChestXray-NIHCC
- **PathVQA**: https://github.com/UCSD-AI4H/PathVQA/issues
- **MedPix**: medpix@mail.nih.gov

---

**Good luck with your medical imaging research!** 🏥🔬
