"""Package local results/thesis/runs as thesis_runs.zip (top folder 'thesis_runs/') to upload as a Kaggle
Dataset input; the Kaggle notebook merges it before running, so finished items are never recomputed.
Run: python scripts/export_runs_for_kaggle.py   ->  ViEGA/thesis_runs.zip
"""
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.thesis import paths  # noqa: E402

with tempfile.TemporaryDirectory() as tmp:
    dst = Path(tmp) / "thesis_runs"
    shutil.copytree(paths.RUNS_DIR, dst, ignore=shutil.ignore_patterns("errors.jsonl"))
    out = shutil.make_archive(str(paths.BASE_DIR / "thesis_runs"), "zip", root_dir=tmp, base_dir="thesis_runs")
print(out)
