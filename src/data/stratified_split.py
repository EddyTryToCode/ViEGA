"""Utility to create a locked, balanced, stratified development subset of VMMU."""

from pathlib import Path
from typing import Optional
import pandas as pd


def create_stratified_dev_manifest(
    full_manifest_path: str = "results/manifests/vmmu_full_vqa_manifest.csv",
    output_path: str = "results/manifests/vmmu_stratified_dev_manifest.csv",
    samples_per_subject: int = 30,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generates a stratified development subset balanced across subjects.
    
    Ensures diagnostics and prompt tuning are not performed on an unrepresentative
    sequential slice of the dataset.
    """
    full_path = Path(full_manifest_path)
    if not full_path.exists():
        raise FileNotFoundError(f"Full manifest not found at '{full_path}'.")

    df = pd.read_csv(full_path)
    
    # Sample balanced set per subject
    dev_dfs = []
    for subject, group in df.groupby("subject"):
        n_sample = min(len(group), samples_per_subject)
        sampled = group.sample(n=n_sample, random_state=random_state)
        dev_dfs.append(sampled)

    dev_df = pd.concat(dev_dfs).sort_values("eval_index").reset_index(drop=True)
    dev_df["dev_index"] = range(len(dev_df))

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    dev_df.to_csv(out_p, index=False)
    print(f"Stratified dev manifest created at '{out_p}' with {len(dev_df)} samples across {df['subject'].nunique()} subjects.")
    return dev_df


if __name__ == "__main__":
    create_stratified_dev_manifest()
