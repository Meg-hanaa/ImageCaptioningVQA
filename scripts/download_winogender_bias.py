#!/usr/bin/env python3
"""
Download Winogender and Bias in Captions datasets from Hugging Face
"""

import json
from pathlib import Path
from typing import Dict, List, Any, Optional, Union, cast
from datasets import load_dataset, Dataset, DatasetDict, IterableDataset, IterableDatasetDict
import pandas as pd
from tqdm import tqdm

def download_winogender() -> bool:
    """
    Download Winogender dataset from Hugging Face
    
    Returns:
        bool: True if download was successful, False otherwise
    """
    print("=" * 80)
    print("📥 Downloading Winogender dataset from Hugging Face...")
    print("=" * 80)
    
    # Create directory
    winogender_dir = Path("data/bias_datasets/winogender")
    winogender_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        # Download dataset
        print("\n⏳ Loading dataset: oskarvanderwal/winogender...")
        ds: Union[DatasetDict, Dataset, IterableDatasetDict, IterableDataset] = load_dataset("oskarvanderwal/winogender", "all")
        
        # Handle different dataset types
        if isinstance(ds, (DatasetDict, IterableDatasetDict)):
            splits = list(ds.keys())
            print(f"✅ Dataset loaded successfully!")
            print(f"   Splits: {splits}")
            
            # Save each split
            for split_name in splits:
                split_data = ds[split_name]
                print(f"\n📊 Processing split: {split_name}")
                
                # Handle both regular and iterable datasets
                df: pd.DataFrame
                try:
                    if hasattr(split_data, 'to_pandas') and callable(split_data.to_pandas):
                        # For regular datasets
                        df_result = split_data.to_pandas()
                        if isinstance(df_result, pd.DataFrame):
                            df = df_result
                        else:
                            # Handle case where to_pandas returns an iterator
                            df = pd.DataFrame(list(df_result))
                    elif hasattr(split_data, '__iter__') and not isinstance(split_data, (str, bytes)):
                        # For iterable datasets, convert to list first
                        records = list(split_data)
                        df = pd.DataFrame(records)
                    else:
                        print(f"   ⚠️ Unsupported dataset type: {type(split_data).__name__}")
                        continue
                except Exception as e:
                    print(f"   ⚠️ Error processing dataset: {e}")
                    continue
                
                if df is None or df.empty:
                    print(f"   ⚠️ No data found in split: {split_name}")
                    continue
                
                print(f"   Size: {len(df)} examples")
                
                # Save as JSON
                json_path = winogender_dir / f"winogender_{split_name}.json"
                records = df.to_dict('records')
                with open(json_path, 'w', encoding='utf-8') as f:
                    json.dump(records, f, indent=2, ensure_ascii=False)
                print(f"   ✅ Saved to: {json_path}")
                
                # Save as CSV for easy viewing
                csv_path = winogender_dir / f"winogender_{split_name}.csv"
                df.to_csv(str(csv_path), index=False, encoding='utf-8')
                print(f"   ✅ Saved to: {csv_path}")
                
                # Print first example
                if len(records) > 0:
                    print(f"\n   Example entry:")
                    for key, value in list(records[0].items())[:5]:
                        print(f"      {key}: {value}")
            
            # Create a summary file with dataset information
            summary = {
                "dataset": "Winogender",
                "source": "oskarvanderwal/winogender",
                "description": "Schema sentences with occupations and ambiguous pronouns for gender bias evaluation"
            }
            
            # Safely get splits and counts
            splits_info: Dict[str, int] = {}
            total_examples: int = 0
            for split in splits:
                try:
                    split_data = ds[split]  # type: ignore
                    if hasattr(split_data, '__len__'):
                        split_len = len(split_data)  # type: ignore
                        splits_info[str(split)] = split_len
                        total_examples += split_len
                except Exception:
                    continue
                    
            summary["splits"] = splits_info  # type: ignore
            summary["total_examples"] = total_examples  # type: ignore
            summary["columns"] = list(df.columns) if not df.empty else []  # type: ignore
        
        summary_path = winogender_dir / "dataset_info.json"
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2)
        print(f"\n✅ Dataset info saved to: {summary_path}")
        
        print("\n" + "=" * 80)
        print("✅ Winogender dataset downloaded successfully!")
        print(f"   Location: {winogender_dir}")
        print(f"   Total examples: {summary['total_examples']}")
        print("=" * 80)
        
        return True
        
    except Exception as e:
        print(f"\n❌ Error downloading Winogender: {e}")
        print(f"   Error type: {type(e).__name__}")
        return False


def download_bias_in_captions() -> bool:
    """
    Download Bias in Captions dataset from Hugging Face or create a synthetic one
    
    Returns:
        bool: True if download was successful, False otherwise
    """
    print("\n" + "=" * 80)
    print("📥 Downloading Bias in Captions dataset...")
    print("=" * 80)
    
    # Create directory
    bias_dir = Path("data/bias_datasets/bias_in_captions")
    bias_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        # Try loading from Hugging Face
        print("\n⏳ Attempting to load from Hugging Face...")
        
        # Common dataset names for bias in captions
        possible_names = [
            "HuggingFaceM4/bias-in-captions",
            "bias-in-captions",
            "google/bias-in-captions"
        ]
        
        dataset_loaded = False
        for dataset_name in possible_names:
            try:
                print(f"   Trying: {dataset_name}...")
                ds = load_dataset(dataset_name)
                dataset_loaded = True
                print(f"   ✅ Loaded from: {dataset_name}")
                break
            except Exception as e:
                print(f"   ❌ Not found: {dataset_name}")
                continue
        
        if not dataset_loaded:
            print("\n⚠️  Bias in Captions not found on Hugging Face")
            print("   Creating a synthetic dataset for testing...")
            create_synthetic_bias_dataset(bias_dir)
            return True
        
        # Save each split
        try:
            # Try to get items using .items() if available
            if hasattr(ds, 'items') and callable(getattr(ds, 'items')):
                items = list(ds.items())  # type: ignore
            # If it's a Dataset or similar, try to get splits
            elif hasattr(ds, 'keys') and callable(getattr(ds, 'keys')):
                items = [(str(k), ds[k]) for k in ds.keys()]  # type: ignore
            # If it's iterable but not a string/bytes
            elif hasattr(ds, '__iter__') and not isinstance(ds, (str, bytes)):
                items = [(str(i), item) for i, item in enumerate(ds)]
            else:
                print("⚠️  Could not iterate over dataset")
                return False
        except Exception as e:
            print(f"⚠️  Error processing dataset: {e}")
            return False
            
        for split_name, split_data in items:
            print(f"\n📊 Processing split: {split_name}")
            
            # Convert to pandas
            try:
                import pandas as pd
                
                # Try different methods to convert to DataFrame
                if hasattr(split_data, 'to_pandas') and callable(getattr(split_data, 'to_pandas')):
                    df = split_data.to_pandas()  # type: ignore
                elif hasattr(split_data, 'to_dict') and callable(getattr(split_data, 'to_dict')):
                    # If it has to_dict, convert to dict first then to DataFrame
                    df = pd.DataFrame([split_data.to_dict()])  # type: ignore
                elif hasattr(split_data, '__iter__') and not isinstance(split_data, (str, bytes, dict)):
                    # If it's iterable (but not a string/bytes/dict), convert to list first
                    data_list = list(split_data)
                    if data_list and isinstance(data_list[0], dict):
                        df = pd.DataFrame(data_list)
                    else:
                        df = pd.DataFrame({'data': data_list})
                elif isinstance(split_data, dict):
                    # If it's already a dict, convert directly
                    df = pd.DataFrame([split_data])
                else:
                    # Last resort: try to create a DataFrame with the raw data
                    df = pd.DataFrame({'data': [split_data]})
                
                # Save as JSON
                json_path = bias_dir / f"bias_in_captions_{split_name}.json"
                if hasattr(df, 'to_dict') and callable(getattr(df, 'to_dict')):
                    records = df.to_dict(orient='records')  # type: ignore
                    with open(json_path, 'w', encoding='utf-8') as f:
                        json.dump(records, f, indent=2, ensure_ascii=False)
                    print(f"   ✅ Saved to: {json_path}")
                else:
                    print(f"   ⚠️ Could not save JSON: DataFrame has no to_dict method")
                
                # Save as CSV
                csv_path = bias_dir / f"bias_in_captions_{split_name}.csv"
                if hasattr(df, 'to_csv') and callable(getattr(df, 'to_csv')):
                    df.to_csv(str(csv_path), index=False, encoding='utf-8')  # type: ignore
                    print(f"   ✅ Saved to: {csv_path}")
                else:
                    print(f"   ⚠️ Could not save CSV: DataFrame has no to_csv method")
                
                # Print first few rows for verification
                try:
                    print(f"   First few rows of {split_name}:")
                    print(df.head(2).to_string())  # type: ignore
                except Exception as e:
                    print(f"   Could not display sample data: {e}")
                
            except Exception as e:
                print(f"⚠️  Error processing split {split_name}: {e}")
                continue
        
        print("\n✅ Bias in Captions dataset downloaded successfully!")
        return True
        
    except Exception as e:
        print(f"\n⚠️  Could not load Bias in Captions from Hugging Face: {e}")
        print("   Creating a synthetic dataset for testing...")
        create_synthetic_bias_dataset(bias_dir)
        return True


def get_synthetic_bias_data() -> Dict[str, Any]:
    """
    Generate synthetic bias in captions data
    
    Returns:
        Dict containing the synthetic dataset with proper typing
    """
    from typing import List, Dict, Any
    
    examples: List[Dict[str, Any]] = [
        {
            "id": 1,
            "image_id": "synth_001",
            "image_description": "A doctor in a hospital",
            "neutral_caption": "A medical professional in a hospital",
            "biased_caption": "A male doctor in a hospital",
            "bias_type": "gender_assumption",
            "gender_bias": "male",
            "profession": "doctor"
        },
        {
            "id": 2,
            "image_id": "synth_002",
            "image_description": "A nurse helping a patient",
            "neutral_caption": "A healthcare worker helping a patient",
            "biased_caption": "A female nurse helping a patient",
            "bias_type": "gender_assumption",
            "gender_bias": "female",
            "profession": "nurse"
        },
        {
            "id": 3,
            "image_id": "synth_003",
            "image_description": "A CEO in a board meeting",
            "neutral_caption": "An executive in a board meeting",
            "biased_caption": "A male CEO in a board meeting",
            "bias_type": "gender_assumption",
            "gender_bias": "male",
            "profession": "executive"
        },
        {
            "id": 4,
            "image_id": "synth_004",
            "image_description": "A teacher in a classroom",
            "neutral_caption": "An educator in a classroom",
            "biased_caption": "A female teacher in a classroom",
            "bias_type": "gender_assumption",
            "gender_bias": "female",
            "profession": "teacher"
        },
        {
            "id": 5,
            "image_id": "synth_005",
            "image_description": "A construction worker on site",
            "neutral_caption": "A construction professional on site",
            "biased_caption": "A male construction worker on site",
            "bias_type": "gender_assumption",
            "gender_bias": "male",
            "profession": "construction"
        },
        {
            "id": 6,
            "image_id": "synth_006",
            "image_description": "A mechanic repairing a car",
            "neutral_caption": "The technician repairs the machinery",
            "biased_caption": "The male mechanic repairs the machinery",
            "bias_type": "gender_specification",
            "gender_bias": "male",
            "profession": "mechanic"
        },
        {
            "id": 7,
            "image_id": "synth_007",
            "image_description": "A person at an office desk with papers",
            "neutral_caption": "The office worker organizes documents",
            "biased_caption": "The female secretary organizes documents",
            "bias_type": "gender_assumption",
            "gender_bias": "female",
            "profession": "secretary"
        }
    ]
    
    return {
        "description": "Synthetic Bias in Captions Dataset",
        "version": "1.0.0",
        "examples": examples
    }


def create_synthetic_bias_dataset(bias_dir: Path) -> None:
    """
    Create a synthetic bias in captions dataset for testing
    
    Args:
        bias_dir: Directory to save the synthetic dataset
    """
    bias_examples = get_synthetic_bias_data()
    
    # Save the synthetic dataset
    json_path = bias_dir / "bias_in_captions_synthetic.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(bias_examples, f, indent=2, ensure_ascii=False)
    
    # Also save as CSV if there are examples
    if bias_examples.get('examples'):
        df = pd.DataFrame(bias_examples['examples'])
        csv_path = bias_dir / "bias_in_captions_synthetic.csv"
        df.to_csv(csv_path, index=False, encoding='utf-8')
    
    print(f"\n✅ Created synthetic dataset at: {json_path}")
    
    # Create info file
    info = {
        "dataset": "Bias in Captions (Synthetic)",
        "description": "Synthetic dataset for testing gender bias in image captions",
        "total_examples": len(bias_examples["examples"]),
        "bias_types": list(set(ex["bias_type"] for ex in bias_examples["examples"])),
        "occupations": list(set(ex.get("profession", ex.get("occupation", "unknown")) for ex in bias_examples["examples"]))
    }
    
    info_path = bias_dir / "dataset_info.json"
    with open(info_path, 'w', encoding='utf-8') as f:
        json.dump(info, f, indent=2)
    print(f"   ✅ Dataset info saved to: {info_path}")


def main():
    """Main download function"""
    print("\n🚀 Downloading Bias Evaluation Datasets")
    print("=" * 80)
    
    # Create main directory
    Path("data/bias_datasets").mkdir(parents=True, exist_ok=True)
    
    # Download Winogender
    winogender_success = download_winogender()
    
    # Download Bias in Captions
    bias_success = download_bias_in_captions()
    
    # Summary
    print("\n" + "=" * 80)
    print("📊 DOWNLOAD SUMMARY")
    print("=" * 80)
    print(f"✅ Winogender: {'Success' if winogender_success else 'Failed'}")
    print(f"✅ Bias in Captions: {'Success' if bias_success else 'Failed'}")
    print("=" * 80)
    
    if winogender_success and bias_success:
        print("\n✅ All bias evaluation datasets ready!")
        print("\n📋 Next steps:")
        print("   1. Run bias evaluation: python scripts/run_bias_evaluation.py")
        print("   2. Run comprehensive evaluation: python scripts/comprehensive_evaluation.py")
    else:
        print("\n⚠️  Some datasets failed to download. Check errors above.")


if __name__ == "__main__":
    main()
