"""Build a small, self-contained bundle to upload as a Kaggle Dataset.

Contents: src/, configs/thesis_models.yaml, results/thesis/{sets,variants}, and parquet subsets
(only the ids in the chosen sets) under data/data/ with the same file-name pattern as the full repo,
so src.thesis.data works unchanged. No secrets (.env, api keys) are included.

Run: python scripts/export_kaggle_bundle.py --sets H F --out kaggle_bundle
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pyarrow.parquet as pq
import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.thesis import data, paths  # noqa: E402

SPLITS_ALL_ROWS = ["random_subset_vqa", "cropped_random_subset_vqa", "cropped_random_subset_vqa_description"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=["H", "F", "T", "M", "X"])
    ap.add_argument("--out", default="kaggle_bundle")
    ap.add_argument("--zip", action="store_true", help="also write <out>.zip (upload this to Kaggle)")
    args = ap.parse_args()

    out = paths.BASE_DIR / args.out
    if out.exists():
        shutil.rmtree(out)
    ids = sorted({r["sample_id"] for s in args.sets for r in data.read_set(s)})

    shutil.copytree(paths.BASE_DIR / "src", out / "src", ignore=shutil.ignore_patterns("__pycache__", "notebook_generators"))
    (out / "configs").mkdir(parents=True)
    shutil.copy(paths.MODELS_CONFIG, out / "configs" / "thesis_models.yaml")
    for sub in ("sets", "variants"):
        src_dir = paths.RESULTS_DIR / sub
        if src_dir.exists():
            shutil.copytree(src_dir, out / "results" / "thesis" / sub)

    # baseline predictions: needed for the budget-exhausted filter (I7) and paired analyses
    base_dst = out / paths.BASELINE_THINKING_PREDICTIONS.relative_to(paths.BASE_DIR)
    base_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(paths.BASELINE_THINKING_PREDICTIONS, base_dst)

    data_out = out / "data" / "data"
    data_out.mkdir(parents=True)
    tables = [pq.read_table(f, filters=[("ID", "in", ids)]) for f in data.parquet_files("full_vqa")]
    pq.write_table(pa.concat_tables(tables), data_out / "full_vqa-00000-of-00001.parquet")
    for split in SPLITS_ALL_ROWS:
        for f in data.parquet_files(split):
            shutil.copy(f, data_out / f.name)
    for f in paths.DATA_DIR.glob(f"{data.MMMU_PRO_SPLIT}-*.parquet"):  # set M (MMMU-Pro), already a 150-item subset
        shutil.copy(f, data_out / f.name)

    size_mb = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e6
    print(f"bundle: {out}  ids={len(ids)}  size={size_mb:.1f} MB")
    if args.zip:
        archive = shutil.make_archive(str(out), "zip", root_dir=out)
        print(f"zip: {archive}  ({Path(archive).stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
