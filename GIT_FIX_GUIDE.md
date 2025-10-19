# Git Push Fix - Remove Large Files

## Problem
You're trying to push **17.22 GB** to GitHub, which fails because:
- GitHub limit: ~2 GB per push
- You have **82,805 data files** tracked by git (COCO dataset images)
- Total: 82,960 files

## Root Cause
The `data/` folder with COCO dataset images and zip files was accidentally committed to git.

## Solution Steps

### Step 1: Remove data files from git (IN PROGRESS)
```powershell
git rm -r --cached data/
```
**Status**: Running now (takes 5-10 minutes for 82,805 files)

### Step 2: Add .gitignore
Already created! The `.gitignore` file now excludes:
- `data/` folder
- `datasets/` folder
- Model files (*.bin, *.safetensors, etc.)
- `.venv/` folder
- Cache files

### Step 3: Commit the changes
After Step 1 completes:
```powershell
git add .gitignore
git commit -m "Remove large data files and add .gitignore"
```

### Step 4: Push to GitHub
```powershell
git push -u origin main
```

**Expected result**: Should push successfully (only ~50 MB of code)

---

## What Files Should Be in Git?

### ✅ INCLUDE (Code & Documentation)
- Python source files (`*.py`)
- Configuration files (`*.yaml`, `*.json`, `*.toml`)
- Documentation (`*.md`, `README`)
- Requirements (`requirements.txt`)
- Scripts (`scripts/*.py`)

### ❌ EXCLUDE (Large/Generated Files)
- **Data files** (`data/`, `datasets/`)
- **Model weights** (`*.bin`, `*.safetensors`, `*.pt`)
- **Virtual environment** (`.venv/`, `venv/`)
- **Cache files** (`__pycache__/`, `.cache/`)
- **Zip archives** (`*.zip`, `*.tar.gz`)
- **Images** (unless they're small examples)

---

## After This Fix

Your repository will contain:
- ~150 Python files (~5 MB)
- Documentation files (~1 MB)
- Configuration files (~100 KB)
- **Total: ~10-50 MB** ✅

The data files will still exist on your local machine but won't be tracked by git.

---

## If You Need to Share Data

### Option 1: Use Git LFS (Large File Storage)
For files 100 MB - 2 GB:
```powershell
git lfs install
git lfs track "*.zip"
git lfs track "data/**"
```

### Option 2: Use External Storage
- Google Drive / OneDrive
- Hugging Face Datasets
- AWS S3 / Azure Blob Storage
- Include download script in repo

### Option 3: Document Download Instructions
Add to README:
```markdown
## Dataset Setup
Download COCO dataset:
1. Visit https://cocodataset.org/
2. Download train2014.zip and val2014.zip
3. Extract to `data/coco/`
```

---

## Verification

After pushing, check:
```powershell
# Check what's tracked
git ls-files | Measure-Object -Line

# Should be ~150 files, not 82,960
```

---

## Prevention

The `.gitignore` file will prevent this from happening again. Always check before committing:
```powershell
# See what will be committed
git status

# If you see data/ or large files, add them to .gitignore first
```

---

## Current Status

⏳ **Waiting for**: `git rm -r --cached data/` to complete (5-10 minutes)

Then run:
```powershell
git add .gitignore
git commit -m "Remove large data files and add .gitignore"
git push -u origin main
```

**This should fix your push issue!**
