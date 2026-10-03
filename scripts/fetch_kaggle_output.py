"""Download only the results (thesis_runs/, cli.log, kernel log) of a finished Kaggle notebook and merge them.

The stock `kaggle kernels output` fetches only the first page; this pages through all output files.
Run: python scripts/fetch_kaggle_output.py hongminhquyn/notebookaadbc85668
Needs ~/.kaggle/kaggle.json (Kaggle → Settings → API → Create New Token).
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import requests
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest

ROOT = Path(__file__).resolve().parent.parent


def main(ref: str) -> None:
    owner, slug = ref.split("/")
    api = KaggleApi()
    api.authenticate()
    out = Path(tempfile.mkdtemp(prefix="kaggle_out_"))
    token, got, listed = None, [], 0
    with api.build_kaggle_client() as k:
        while True:
            req = ApiListKernelSessionOutputRequest()
            req.user_name, req.kernel_slug = owner, slug
            if token:
                req.page_token = token
            resp = k.kernels.kernels_api_client.list_kernel_session_output(req)
            for it in resp.files:
                listed += 1
                if it.file_name.startswith("thesis_runs/") or it.file_name in ("cli.log", "cmake.log"):
                    p = out / it.file_name
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(requests.get(it.url, timeout=300).content)
                    got.append(it.file_name)
            if resp.log:
                (out / f"{slug}.log").write_text(resp.log)
            token = resp.next_page_token
            if not token:
                break
    print(f"listed {listed} output files, downloaded {len(got)} -> {out}")
    if (out / "thesis_runs").exists():
        subprocess.run([sys.executable, str(ROOT / "scripts" / "merge_runs.py"), str(out / "thesis_runs")], check=True)
        subprocess.run([sys.executable, "-m", "src.thesis.cli", "status"], cwd=ROOT, check=True)
        print("\n=== integrity checks ===")
        rc = subprocess.run([sys.executable, str(ROOT / "scripts" / "validate_runs.py")], cwd=ROOT).returncode
        print("VALIDATION FAILED — do not use these results before inspecting" if rc else "validation passed")


if __name__ == "__main__":
    main(sys.argv[1])
