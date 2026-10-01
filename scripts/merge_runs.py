"""Merge run outputs downloaded from Kaggle/Modal into results/thesis/runs (dedup by sample_id).

Usage: python scripts/merge_runs.py path/to/thesis_runs_or_zip [more ...]
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.thesis import paths  # noqa: E402


def merge_jsonl(src: Path, dst: Path) -> int:
    seen = set()
    if dst.exists():
        seen = {json.loads(l).get("sample_id") for l in dst.open(encoding="utf-8") if l.strip()}
    dst.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with dst.open("a", encoding="utf-8") as out:
        for line in src.open(encoding="utf-8"):
            if not line.strip():
                continue
            sid = json.loads(line).get("sample_id")
            if sid not in seen:
                out.write(line if line.endswith("\n") else line + "\n")
                seen.add(sid)
                n += 1
    return n


def merge_dir(root: Path) -> int:
    total = 0
    for f in root.rglob("*.jsonl"):
        if f.name == "errors.jsonl":
            continue
        total += merge_jsonl(f, paths.RUNS_DIR / f.relative_to(root))
    for f in root.rglob("run_config.yaml"):
        dst = paths.RUNS_DIR / f.relative_to(root)
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, dst)
    return total


def main() -> None:
    for arg in sys.argv[1:]:
        p = Path(arg)
        if p.suffix == ".zip":
            with tempfile.TemporaryDirectory() as tmp:
                zipfile.ZipFile(p).extractall(tmp)
                n = merge_dir(Path(tmp))
        else:
            n = merge_dir(p)
        print(f"{arg}: merged {n} new records into {paths.RUNS_DIR}")


if __name__ == "__main__":
    main()
