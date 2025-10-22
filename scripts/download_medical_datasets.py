"""
Download Medical Imaging Datasets for Image Captioning and VQA

Datasets:
- Image Captioning: IU X-Ray, PadChest, CheXpert, NIH ChestX-ray14
- VQA: PathVQA, MedPix
"""

import os
import sys
import requests
from pathlib import Path
import zipfile
import tarfile
import gzip
import shutil
from tqdm import tqdm

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

DATA_DIR = project_root / "data" / "medical"
DATA_DIR.mkdir(parents=True, exist_ok=True)

def download_file(url, destination, description="Downloading"):
    """Download file with progress bar"""
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))
    
    with open(destination, 'wb') as f, tqdm(
        desc=description,
        total=total_size,
        unit='B',
        unit_scale=True,
        unit_divisor=1024,
    ) as pbar:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)
                pbar.update(len(chunk))

def extract_archive(archive_path, extract_to):
    """Extract zip, tar, or tar.gz files"""
    print(f"Extracting {archive_path.name}...")
    
    if archive_path.suffix == '.zip':
        with zipfile.ZipFile(archive_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
    elif archive_path.suffix == '.gz' and archive_path.stem.endswith('.tar'):
        with tarfile.open(archive_path, 'r:gz') as tar_ref:
            tar_ref.extractall(extract_to)
    elif archive_path.suffix == '.tar':
        with tarfile.open(archive_path, 'r') as tar_ref:
            tar_ref.extractall(extract_to)
    
    print(f"✅ Extracted to {extract_to}")

# ============================================================================
# IMAGE CAPTIONING DATASETS
# ============================================================================

def download_iu_xray():
    """
    IU X-Ray Dataset (Indiana University Chest X-rays)
    - 7,470 chest X-ray images (3,955 reports)
    - Frontal and lateral views
    - Available in PNG and DICOM formats
    
    License: CC BY-NC-ND 4.0 (Non-commercial, No derivatives)
    Source: https://openi.nlm.nih.gov/
    """
    print("\n" + "="*80)
    print("📥 IU X-RAY DATASET (Indiana University)")
    print("="*80)
    
    dataset_dir = DATA_DIR / "iu_xray"
    dataset_dir.mkdir(exist_ok=True)
    
    print(f"""
    📋 DATASET INFO:
    - 7,470 chest X-ray images
    - 3,955 radiology reports (XML format)
    - License: CC BY-NC-ND 4.0 (Non-commercial use only)
    
    📥 DIRECT DOWNLOAD LINKS:
    
    1. PNG Images (~5 GB):
       https://openi.nlm.nih.gov/imgs/collections/NLMCXR_png.tgz
    
    2. DICOM Images (larger):
       https://openi.nlm.nih.gov/imgs/collections/NLMCXR_dcm.tgz
    
    3. Reports (XML):
       https://openi.nlm.nih.gov/imgs/collections/NLMCXR_reports.tgz
    
    4. Term Mapping (Excel):
       https://openi.nlm.nih.gov/imgs/collections/radiology_vocabulary_final.xlsx
    
    📥 DOWNLOAD COMMANDS:
    
    Windows (PowerShell):
    ```powershell
    cd {dataset_dir}
    
    # Download PNG images (~5 GB)
    Invoke-WebRequest -Uri "https://openi.nlm.nih.gov/imgs/collections/NLMCXR_png.tgz" -OutFile "NLMCXR_png.tgz"
    
    # Download reports
    Invoke-WebRequest -Uri "https://openi.nlm.nih.gov/imgs/collections/NLMCXR_reports.tgz" -OutFile "NLMCXR_reports.tgz"
    
    # Extract (requires 7-Zip or tar)
    tar -xzf NLMCXR_png.tgz
    tar -xzf NLMCXR_reports.tgz
    ```
    
    Linux/Mac:
    ```bash
    cd {dataset_dir}
    
    # Download PNG images
    wget https://openi.nlm.nih.gov/imgs/collections/NLMCXR_png.tgz
    
    # Download reports
    wget https://openi.nlm.nih.gov/imgs/collections/NLMCXR_reports.tgz
    
    # Extract
    tar -xzf NLMCXR_png.tgz
    tar -xzf NLMCXR_reports.tgz
    ```
    
    ⚖️  LICENSE & USAGE:
    - License: Creative Commons BY-NC-ND 4.0
    - ✅ Allowed: Research, education, personal use
    - ❌ Not allowed: Commercial use, derivatives/modifications
    - 📝 Required: Attribution to NLM/NIH
    - 🚫 Do not share: Forward requests to Open-i instead
    
    📚 CITATION:
    Please cite: https://pubmed.ncbi.nlm.nih.gov/26133894/
    
    Demner-Fushman D, Kohli MD, Rosenman MB, et al. 
    "Preparing a collection of radiology examinations for distribution and retrieval."
    J Am Med Inform Assoc. 2016;23(2):304-310.
    
    Expected structure after extraction:
    {dataset_dir}/
        ├── NLMCXR_png/
        │   ├── CXR1_1_IM-0001-3001.png
        │   ├── CXR1_1_IM-0001-4001.png
        │   └── ...
        ├── NLMCXR_reports/
        │   ├── 1.xml
        │   ├── 2.xml
        │   └── ...
        └── radiology_vocabulary_final.xlsx
    """.format(dataset_dir=dataset_dir))
    
    print("""
    ⚠️  IMPORTANT: Open-i links are currently DOWN due to government funding.
    
    📥 ALTERNATIVE: Use Kaggle (Recommended)
    
    1. Install Kaggle CLI:
       pip install kaggle
    
    2. Get API token:
       - Visit: https://www.kaggle.com/settings
       - Click "Create New Token"
       - Save kaggle.json to: C:\\Users\\{username}\\.kaggle\\
    
    3. Download:
       cd {dataset_dir}
       kaggle datasets download -d raddar/chest-xrays-indiana-university
       Expand-Archive chest-xrays-indiana-university.zip -DestinationPath .
    
    See IU_XRAY_ALTERNATIVE_DOWNLOADS.md for detailed instructions.
    """.format(dataset_dir=dataset_dir, username=os.environ.get('USERNAME', 'YourUsername')))
    
    # Offer to download via Kaggle
    choice = input("\n📥 Try downloading via Kaggle now? (requires Kaggle CLI setup) (y/n): ").strip().lower()
    
    if choice == 'y':
        try:
            import subprocess
            
            # Check if kaggle is installed
            result = subprocess.run(['kaggle', '--version'], capture_output=True, text=True)
            if result.returncode != 0:
                print("\n❌ Kaggle CLI not installed. Installing...")
                subprocess.run([sys.executable, '-m', 'pip', 'install', 'kaggle'], check=True)
            
            print("\n⏬ Downloading from Kaggle (~14 GB, this will take a while)...")
            print("Make sure you have set up your Kaggle API token!")
            
            # Download via Kaggle
            subprocess.run([
                'kaggle', 'datasets', 'download',
                '-d', 'raddar/chest-xrays-indiana-university',
                '-p', str(dataset_dir)
            ], check=True)
            
            # Extract
            zip_file = dataset_dir / "chest-xrays-indiana-university.zip"
            if zip_file.exists():
                print("\n📦 Extracting...")
                extract_archive(zip_file, dataset_dir)
                print("\n✅ IU X-Ray dataset downloaded successfully from Kaggle!")
                print(f"📁 Location: {dataset_dir}")
            else:
                print("\n❌ Download failed. Please check your Kaggle API setup.")
            
        except subprocess.CalledProcessError as e:
            print(f"\n❌ Error: {e}")
            print("\n💡 Please set up Kaggle CLI manually:")
            print("   1. pip install kaggle")
            print("   2. Get API token from https://www.kaggle.com/settings")
            print("   3. Save to C:\\Users\\{username}\\.kaggle\\kaggle.json".format(username=os.environ.get('USERNAME', 'YourUsername')))
        except Exception as e:
            print(f"\n❌ Error downloading: {e}")
            print("Please download manually - see IU_XRAY_ALTERNATIVE_DOWNLOADS.md")
    
    return dataset_dir

def download_padchest():
    """
    PadChest Dataset
    - 160,000+ chest X-ray images
    - 27 different positions
    - 174 different radiographic findings
    - 19 differential diagnoses
    
    Source: http://bimcv.cipf.es/bimcv-projects/padchest/
    """
    print("\n" + "="*80)
    print("📥 PADCHEST DATASET")
    print("="*80)
    
    dataset_dir = DATA_DIR / "padchest"
    dataset_dir.mkdir(exist_ok=True)
    
    print("""
    ⚠️  MANUAL DOWNLOAD REQUIRED
    
    PadChest is a very large dataset (~1TB) and requires registration:
    
    Steps:
    1. Visit: http://bimcv.cipf.es/bimcv-projects/padchest/
    2. Register and request access
    3. Download the dataset (WARNING: ~1TB)
    4. Extract to: {dataset_dir}
    
    Alternative - Use subset:
    You can download a smaller subset for testing:
    - Labels CSV: Available directly from the website
    - Sample images: Download first 1000 images
    
    Expected structure:
    {dataset_dir}/
        ├── images/
        │   ├── 0/
        │   ├── 1/
        │   └── ...
        └── PADCHEST_chest_x_ray_images_labels_160K_01.02.19.csv
    """.format(dataset_dir=dataset_dir))
    
    return dataset_dir

def download_chexpert():
    """
    CheXpert Dataset
    - 224,316 chest X-rays from 65,240 patients
    - 14 observations (labels)
    - Uncertainty labels
    
    Source: https://stanfordmlgroup.github.io/competitions/chexpert/
    """
    print("\n" + "="*80)
    print("📥 CHEXPERT DATASET")
    print("="*80)
    
    dataset_dir = DATA_DIR / "chexpert"
    dataset_dir.mkdir(exist_ok=True)
    
    print("""
    ⚠️  MANUAL DOWNLOAD REQUIRED
    
    CheXpert requires registration with Stanford:
    
    Steps:
    1. Visit: https://stanfordmlgroup.github.io/competitions/chexpert/
    2. Register with your institution email
    3. Download CheXpert v1.0 dataset (~440GB)
    4. Extract to: {dataset_dir}
    
    Alternative - Use smaller version:
    - CheXpert Small (~11GB): Downsampled version
    - Download from: https://stanfordaimi.azurewebsites.net/datasets/8cbd9ed4-2eb9-4565-affc-111cf4f7ebe2
    
    Expected structure:
    {dataset_dir}/
        ├── train/
        │   ├── patient00001/
        │   │   ├── study1/
        │   │   │   ├── view1_frontal.jpg
        │   │   │   └── ...
        │   └── ...
        ├── valid/
        ├── train.csv
        └── valid.csv
    """.format(dataset_dir=dataset_dir))
    
    return dataset_dir

def download_nih_chestxray14():
    """
    NIH ChestX-ray14 Dataset
    - 112,120 frontal-view X-ray images
    - 30,805 unique patients
    - 14 disease labels
    
    Source: https://nihcc.app.box.com/v/ChestXray-NIHCC
    """
    print("\n" + "="*80)
    print("📥 NIH CHEST X-RAY 14 DATASET")
    print("="*80)
    
    dataset_dir = DATA_DIR / "nih_chestxray14"
    dataset_dir.mkdir(exist_ok=True)
    
    print("""
    ⚠️  MANUAL DOWNLOAD REQUIRED
    
    NIH ChestX-ray14 is available from NIH Box:
    
    Steps:
    1. Visit: https://nihcc.app.box.com/v/ChestXray-NIHCC
    2. Download all image files (12 zip files, ~42GB each)
       - images_001.tar.gz
       - images_002.tar.gz
       - ... (up to images_012.tar.gz)
    3. Download metadata:
       - Data_Entry_2017.csv
       - BBox_List_2017.csv
    4. Extract all to: {dataset_dir}
    
    Download script (Linux/Mac):
    ```bash
    cd {dataset_dir}
    
    # Download images (this will take a long time)
    for i in {{001..012}}; do
        wget https://nihcc.app.box.com/shared/static/vfk49d74nhbxq3nqjg0900w5nvkorp5c.gz -O images_${{i}}.tar.gz
    done
    
    # Download metadata
    wget https://nihcc.app.box.com/shared/static/vfk49d74nhbxq3nqjg0900w5nvkorp5c.gz -O Data_Entry_2017.csv
    ```
    
    Expected structure:
    {dataset_dir}/
        ├── images/
        │   ├── 00000001_000.png
        │   ├── 00000001_001.png
        │   └── ...
        ├── Data_Entry_2017.csv
        └── BBox_List_2017.csv
    """.format(dataset_dir=dataset_dir))
    
    return dataset_dir

# ============================================================================
# BONUS: TUBERCULOSIS DATASETS
# ============================================================================

def download_tb_datasets():
    """
    Tuberculosis Chest X-ray Datasets
    - Montgomery County (138 images)
    - Shenzhen Hospital (615 images)
    
    Source: NLM/NIH
    """
    print("\n" + "="*80)
    print("📥 TUBERCULOSIS CHEST X-RAY DATASETS")
    print("="*80)
    
    dataset_dir = DATA_DIR / "tuberculosis"
    dataset_dir.mkdir(exist_ok=True)
    
    print(f"""
    📋 TWO DATASETS AVAILABLE:
    
    1. Montgomery County Dataset (USA):
       - 138 posterior-anterior X-rays
       - 80 normal, 58 abnormal (TB manifestations)
       - DICOM format
       - Includes radiology readings
       - Size: ~100 MB
    
    2. Shenzhen Hospital Dataset (China):
       - 615 X-rays total
       - 340 normal, 275 abnormal (TB)
       - JPEG format
       - Size: ~500 MB
    
    📥 DIRECT DOWNLOAD LINKS:
    
    Montgomery County:
    https://lhncbc.nlm.nih.gov/LHC-downloads/downloads.html#tuberculosis-image-data-sets
    
    Shenzhen Hospital:
    https://lhncbc.nlm.nih.gov/LHC-downloads/downloads.html#tuberculosis-image-data-sets
    
    📥 DOWNLOAD COMMANDS:
    
    Windows (PowerShell):
    ```powershell
    cd {dataset_dir}
    
    # Montgomery County
    Invoke-WebRequest -Uri "https://lhncbc.nlm.nih.gov/LHC-downloads/dataset/tuberculosis-chest-xray-image-data-sets/MontgomerySet.zip" -OutFile "MontgomerySet.zip"
    Expand-Archive MontgomerySet.zip -DestinationPath montgomery
    
    # Shenzhen Hospital
    Invoke-WebRequest -Uri "https://lhncbc.nlm.nih.gov/LHC-downloads/dataset/tuberculosis-chest-xray-image-data-sets/ChinaSet.zip" -OutFile "ChinaSet.zip"
    Expand-Archive ChinaSet.zip -DestinationPath shenzhen
    ```
    
    Linux/Mac:
    ```bash
    cd {dataset_dir}
    
    # Montgomery County
    wget https://lhncbc.nlm.nih.gov/LHC-downloads/dataset/tuberculosis-chest-xray-image-data-sets/MontgomerySet.zip
    unzip MontgomerySet.zip -d montgomery
    
    # Shenzhen Hospital
    wget https://lhncbc.nlm.nih.gov/LHC-downloads/dataset/tuberculosis-chest-xray-image-data-sets/ChinaSet.zip
    unzip ChinaSet.zip -d shenzhen
    ```
    
    ⚖️  LICENSE & USAGE:
    - Public domain (NLM/NIH)
    - ✅ Allowed: Research, education, any use
    - 📝 Required: Attribution to NLM/NIH
    - 🚫 Do not share: Forward requests to NLM instead
    
    📚 CITATION:
    Jaeger S, Candemir S, Antani S, Wáng YX, Lu PX, Thoma G.
    "Two public chest X-ray datasets for computer-aided screening of pulmonary diseases."
    Quant Imaging Med Surg. 2014;4(6):475-477.
    https://lhncbc.nlm.nih.gov/publication/pub9356
    
    Expected structure:
    {dataset_dir}/
        ├── montgomery/
        │   ├── CXR_png/
        │   ├── ManualMask/
        │   └── ClinicalReadings/
        └── shenzhen/
            ├── CXR_png/
            └── ClinicalReadings/
    
    💡 USE CASES:
    - TB detection training
    - Small dataset for testing
    - Abnormality detection
    - Quick validation of models
    """.format(dataset_dir=dataset_dir))
    
    return dataset_dir

# ============================================================================
# VQA DATASETS
# ============================================================================

def download_pathvqa():
    """
    PathVQA Dataset
    - 32,799 questions from 4,998 pathology images
    - Open-ended and yes/no questions
    - Covers various pathology topics
    
    Source: https://github.com/UCSD-AI4H/PathVQA
    """
    print("\n" + "="*80)
    print("📥 PATHVQA DATASET")
    print("="*80)
    
    dataset_dir = DATA_DIR / "pathvqa"
    dataset_dir.mkdir(exist_ok=True)
    
    print("""
    PathVQA can be downloaded from GitHub:
    
    Steps:
    1. Visit: https://github.com/UCSD-AI4H/PathVQA
    2. Clone the repository or download:
       - Images: https://drive.google.com/file/d/1qVrpKMJqLDpXEYkEHXvqKVAtQvcSGPfY/view
       - QA pairs: Available in the GitHub repo
    3. Extract to: {dataset_dir}
    
    Alternative - Direct download:
    ```bash
    cd {dataset_dir}
    
    # Download from Google Drive (requires gdown)
    pip install gdown
    gdown 1qVrpKMJqLDpXEYkEHXvqKVAtQvcSGPfY
    unzip pathvqa_images.zip
    
    # Clone repo for QA pairs
    git clone https://github.com/UCSD-AI4H/PathVQA.git
    ```
    
    Expected structure:
    {dataset_dir}/
        ├── images/
        │   ├── train/
        │   ├── val/
        │   └── test/
        └── qas/
            ├── train_qa.json
            ├── val_qa.json
            └── test_qa.json
    """.format(dataset_dir=dataset_dir))
    
    return dataset_dir

def download_medpix():
    """
    MedPix Database
    - 59,000+ medical images
    - Multiple modalities (X-ray, CT, MRI, etc.)
    - Clinical cases with diagnoses
    
    Source: https://medpix.nlm.nih.gov/home
    """
    print("\n" + "="*80)
    print("📥 MEDPIX DATASET")
    print("="*80)
    
    dataset_dir = DATA_DIR / "medpix"
    dataset_dir.mkdir(exist_ok=True)
    
    print("""
    ⚠️  MANUAL DOWNLOAD REQUIRED
    
    MedPix requires individual case downloads or API access:
    
    Option 1 - Web Interface:
    1. Visit: https://medpix.nlm.nih.gov/home
    2. Search for cases by modality/diagnosis
    3. Download individual cases
    4. Save to: {dataset_dir}
    
    Option 2 - API Access (Recommended):
    1. Register at: https://medpix.nlm.nih.gov/home
    2. Request API access
    3. Use API to bulk download cases
    
    Option 3 - Research Dataset:
    Contact NLM for research dataset access:
    - Email: medpix@mail.nih.gov
    - Request bulk download for research
    
    Expected structure:
    {dataset_dir}/
        ├── cases/
        │   ├── case_001/
        │   │   ├── images/
        │   │   └── metadata.json
        │   └── ...
        └── index.csv
    
    Note: MedPix is best used through their API for automated access.
    """.format(dataset_dir=dataset_dir))
    
    return dataset_dir

# ============================================================================
# MAIN DOWNLOAD FUNCTION
# ============================================================================

def main():
    """Main download orchestrator"""
    print("""
    ╔════════════════════════════════════════════════════════════════════════════╗
    ║                  MEDICAL IMAGING DATASETS DOWNLOADER                       ║
    ║                                                                            ║
    ║  Image Captioning: IU X-Ray, PadChest, CheXpert, NIH ChestX-ray14        ║
    ║  VQA: PathVQA, MedPix                                                     ║
    ╚════════════════════════════════════════════════════════════════════════════╝
    """)
    
    print(f"\n📁 Data will be saved to: {DATA_DIR}")
    print("\n⚠️  NOTE: Most medical datasets require manual download due to:")
    print("   - Privacy/HIPAA regulations")
    print("   - Registration requirements")
    print("   - Large file sizes (100GB+)")
    print("   - Terms of use agreements")
    
    datasets = {
        '1': ('IU X-Ray (Indiana University)', download_iu_xray),
        '2': ('PadChest', download_padchest),
        '3': ('CheXpert', download_chexpert),
        '4': ('NIH ChestX-ray14', download_nih_chestxray14),
        '5': ('PathVQA (Medical VQA)', download_pathvqa),
        '6': ('MedPix', download_medpix),
        '7': ('TB Datasets (Montgomery + Shenzhen)', download_tb_datasets),
        'all': ('All datasets', None)
    }
    
    print("\n" + "="*80)
    print("SELECT DATASETS TO DOWNLOAD:")
    print("="*80)
    for key, (name, _) in datasets.items():
        print(f"  {key}. {name}")
    
    choice = input("\nEnter choice (1-7, 'all', or comma-separated): ").strip().lower()
    
    if choice == 'all':
        selected = list(datasets.keys())[:-1]  # Exclude 'all'
    else:
        selected = [c.strip() for c in choice.split(',')]
    
    downloaded = []
    for sel in selected:
        if sel in datasets and datasets[sel][1] is not None:
            name, func = datasets[sel]
            try:
                path = func()
                downloaded.append((name, path))
            except Exception as e:
                print(f"\n❌ Error downloading {name}: {e}")
    
    # Summary
    print("\n" + "="*80)
    print("📊 DOWNLOAD SUMMARY")
    print("="*80)
    
    if downloaded:
        print("\n✅ Instructions provided for:")
        for name, path in downloaded:
            print(f"   - {name}: {path}")
    
    print("""
    \n📝 NEXT STEPS:
    
    1. Follow the manual download instructions above
    2. Organize datasets in the specified directory structure
    3. Update dataset paths in your training scripts
    4. Check dataset licenses and terms of use
    
    💡 TIP: Start with smaller datasets (IU X-Ray, PathVQA) for testing
         before downloading large datasets (PadChest, NIH ChestX-ray14)
    
    📚 DOCUMENTATION:
    - IU X-Ray: https://openi.nlm.nih.gov/faq
    - PadChest: http://bimcv.cipf.es/bimcv-projects/padchest/
    - CheXpert: https://stanfordmlgroup.github.io/competitions/chexpert/
    - NIH ChestX-ray14: https://nihcc.app.box.com/v/ChestXray-NIHCC
    - PathVQA: https://github.com/UCSD-AI4H/PathVQA
    - MedPix: https://medpix.nlm.nih.gov/home
    """)

if __name__ == "__main__":
    main()
