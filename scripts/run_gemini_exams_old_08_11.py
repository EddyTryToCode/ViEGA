"""Gemini Flash answers on the 500 old EXAMS-V test items (test_en of 02/11), same model and parameters as E18 (reserve).
Purpose (08/11/2026, exploratory, labels of these items are open since 02/11): flag answer keys where Qwen and Gemini agree against the key.
The runner reads items from data/data/full_vqa-*.parquet; here DATA_DIR points to a temporary folder holding only the EXAMS-V file (data/data untouched).
  GOOGLE_CAP_USD=14 python scripts/run_gemini_exams_old_08_11.py  -> results/thesis/runs/E19/gemini_flash/C0/predictions.jsonl
"""
import os
import sys
import tempfile
from pathlib import Path

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R))
from src.thesis import cli, paths  # noqa: E402

d = Path(tempfile.mkdtemp(prefix="examsv_")); (d / "full_vqa-00000-of-00001.parquet").symlink_to(R / "results/thesis/viega/exams_v_full/full_vqa-00001-of-00002.parquet")
paths.DATA_DIR = d
sys.argv = ["thesis", "run-condition", "--exp", "E19", "--set", "EG", "--model", "gemini_flash", "--condition", "C0"]
cli.main()
