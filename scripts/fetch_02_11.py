"""Download chosen output files of a finished notebook of docs/plan_02_11.md and unzip the states. Pages through all output files, retries, checks the zip.
  python scripts/fetch_02_11.py hongminhquyn/vmmu-g-layers states_g.zip gate.json attn_02_11.json attn_02_11.json.scores.npz
  python scripts/fetch_02_11.py hongminhquyn/vmmu-h-evidence states_h.zip gate.json
  python scripts/fetch_02_11.py <ref> --list
"""
import shutil
import sys
import time
import zipfile
from pathlib import Path

import requests
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest

ROOT = Path(__file__).resolve().parent.parent; OUT = ROOT / "results/thesis/kaggle_out"; PROBE = ROOT / "results/thesis/viega/probe"


def main(ref, wanted):
    owner, slug = ref.split("/"); api = KaggleApi(); api.authenticate(); token, files = None, {}
    with api.build_kaggle_client() as k:
        while True:
            req = ApiListKernelSessionOutputRequest(); req.user_name, req.kernel_slug = owner, slug
            if token:
                req.page_token = token
            resp = k.kernels.kernels_api_client.list_kernel_session_output(req); files.update({f.file_name: f.url for f in resp.files}); token = getattr(resp, "next_page_token", None)
            if not token:
                break
    if wanted == ["--list"]:
        print(sorted(files)); return
    d = OUT / slug; d.mkdir(parents=True, exist_ok=True)
    for name in wanted:
        assert name in files, f"{name} not in output: {sorted(files)[:20]}"
        dst = d / name
        for attempt in range(5):
            try:
                with requests.get(files[name], stream=True, timeout=600) as r:
                    r.raise_for_status()
                    with open(dst, "wb") as f:
                        shutil.copyfileobj(r.raw, f, 1 << 20)
                if not name.endswith(".zip") or zipfile.ZipFile(dst).testzip() is None:
                    break
            except Exception as e:
                print("retry", name, repr(e)[:120], flush=True); time.sleep(30)
        else:
            raise SystemExit(f"could not download {name}")
        print(name, round(dst.stat().st_size / 1e6), "MB", flush=True)
        if name.startswith("states_") and name.endswith(".zip"):
            target = PROBE / name[:-4]; assert not target.exists(), f"{target} exists"
            with zipfile.ZipFile(dst) as z:
                names = [n for n in z.namelist() if not n.endswith(".tmp.npz")]; assert all(n.startswith(name[:-4] + "/") and n.endswith(".npz") for n in names), "unexpected path in zip"; z.extractall(PROBE, members=names)
            print(len(names), "files ->", target)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
