"""VMMU dataset loader supporting fast metadata inspection and image extraction."""

import io
import os
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Union
import pandas as pd
from PIL import Image


BASE_DIR = Path(__file__).resolve().parent.parent.parent
PRIMARY_DATA_DIR = BASE_DIR / "data" / "data"
FALLBACK_DATA_DIRS = [
    BASE_DIR / "data" / "data",
    BASE_DIR / "VMMU" / "dataset",
    BASE_DIR / "data",
]


def find_data_dir() -> Path:
    """Locates directory containing VMMU parquet files."""
    for d in FALLBACK_DATA_DIRS:
        if d.exists() and list(d.glob("*.parquet")):
            return d
    return PRIMARY_DATA_DIR


VMMU_DATA_DIR = find_data_dir()


def get_parquet_files(split: str = "full_vqa", data_dir: Optional[Path] = None) -> List[Path]:
    """Retrieve sorted list of Parquet shard paths for a specific dataset split."""
    dirs_to_try = [data_dir] if data_dir else [VMMU_DATA_DIR, *FALLBACK_DATA_DIRS]
    for d in dirs_to_try:
        if d and d.exists():
            pattern = f"{split}-*.parquet"
            files = sorted(d.glob(pattern))
            if not files:
                pattern_direct = f"{split}.parquet"
                files = sorted(d.glob(pattern_direct))
            if files:
                return files
    return []


def load_vqa_dataframe(
    split: str = "full_vqa",
    columns: Optional[List[str]] = None,
    data_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """Loads Parquet shards for a split into a consolidated pandas DataFrame.
    
    Args:
        split: Dataset split name ('full_vqa', 'random_subset_vqa', etc.)
        columns: Optional list of columns to load. Selecting specific columns 
                 (e.g., omitting 'image') significantly improves loading speed 
                 and memory footprint.
        data_dir: Directory containing parquet files.
    """
    files = get_parquet_files(split, data_dir)
    if not files:
        raise FileNotFoundError(f"No parquet shards found for split '{split}'. Checked: {VMMU_DATA_DIR}")

    dfs = []
    for f in files:
        # Attempt loading with pyarrow if available, fallback to fastparquet
        try:
            shard_df = pd.read_parquet(f, columns=columns, engine="pyarrow")
        except Exception:
            shard_df = pd.read_parquet(f, columns=columns)
        dfs.append(shard_df)

    concatenated_df = pd.concat(dfs, ignore_index=True)
    return concatenated_df


def extract_pil_image(image_obj: Any) -> Optional[Image.Image]:
    """Safely converts embedded image representation (bytes, dict, or PIL) to a PIL Image."""
    if image_obj is None:
        return None

    if isinstance(image_obj, Image.Image):
        return image_obj

    if isinstance(image_obj, bytes):
        return Image.open(io.BytesIO(image_obj)).convert("RGB")

    if isinstance(image_obj, dict):
        # HuggingFace Datasets image format: {'bytes': b'...', 'path': '...'}
        if "bytes" in image_obj and image_obj["bytes"] is not None:
            return Image.open(io.BytesIO(image_obj["bytes"])).convert("RGB")
        if "path" in image_obj and os.path.exists(image_obj["path"]):
            return Image.open(image_obj["path"]).convert("RGB")

    return None


def iter_vqa_records(
    split: str = "full_vqa",
    columns: Optional[List[str]] = None,
    data_dir: Optional[Path] = None,
) -> Generator[Dict[str, Any], None, None]:
    """Iterates through records yielding dictionaries, lazily decoding images."""
    df = load_vqa_dataframe(split=split, columns=columns, data_dir=data_dir)
    for _, row in df.iterrows():
        record = row.to_dict()
        if "image" in record and record["image"] is not None:
            record["image"] = extract_pil_image(record["image"])
        yield record
