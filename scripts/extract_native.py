"""Native pre-thinking states from the patched llama-server (docs/agent_live2_prereg.md, step 1).

For every question that has a stored pre-thinking state (results/thesis/viega/probe/states_ckpt/*/<sid>.npz: the probe
training items and every memory episode), one prefill-only request to the patched server returns the states of the last
prompt token at layers 6, 12, 16, 20, 24, 28, 32 (scripts/modal_llama.py). Saved as
results/thesis/viega/probe/states_native/<sid>.npz: H [7 x 4096] float16, prompt_tokens, ms. Restartable.

python scripts/extract_native.py --urls https://...-serve0.modal.run,https://...-serve1.modal.run [--limit N] [--check N]
Token: env VIEGA_LLAMA_TOKEN or file ../ext/.viega_llama_token (never printed).
--check N: also compare the first N against the stored fp16 HF states (cosine per layer) and exit.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

import httpx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.thesis import data, paths  # noqa: E402
from src.thesis.agent_live import ServerSense  # noqa: E402

NATIVE_LAYERS = (6, 12, 16, 20, 24, 28, 32)
CKPT = paths.RESULTS_DIR / "viega" / "probe" / "states_ckpt"
OUT = paths.RESULTS_DIR / "viega" / "probe" / "states_native"
PARAMS = {"temperature": 0.6, "top_p": 0.95, "top_k": 40, "seed": 3411}


def token() -> str:
    t = os.environ.get("VIEGA_LLAMA_TOKEN")
    if not t:
        f = paths.BASE_DIR.parent / "ext" / ".viega_llama_token"
        t = f.read_text().strip()
    return t


def http_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=httpx.Timeout(1800.0, connect=60.0), headers={"Authorization": f"Bearer {token()}"})


def all_sids() -> list:
    return sorted({f.stem for f in CKPT.glob("*/*.npz")})


async def main_async(a) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sids = all_sids()
    if a.check:
        sids = sids[: a.check]
    todo = [s for s in sids if a.check or not (OUT / f"{s}.npz").exists()]
    if a.limit:
        todo = todo[: a.limit]
    print(json.dumps({"questions": len(sids), "todo": len(todo)}), flush=True)
    items = data.load_items(todo)
    http = http_client(); q = asyncio.Queue()
    for s in todo:
        q.put_nowait(s)
    t0 = time.time(); done = [0]; fails = []
    checks = []

    async def worker(url: str) -> None:
        sense = ServerSense(url, items, {}, PARAMS, http, len(NATIVE_LAYERS))
        while True:
            try:
                s = q.get_nowait()
            except asyncio.QueueEmpty:
                return
            for attempt in range(4):
                try:
                    H, ms, n = await sense.states(s)
                    break
                except (httpx.HTTPError, RuntimeError) as e:
                    err = repr(e); await asyncio.sleep(10 * (attempt + 1))
            else:
                fails.append((s, err)); continue
            if a.check:
                ref = np.load(next(CKPT.glob(f"*/{s}.npz")))["H"][0].astype(np.float32)   # [8 layers x 4096], ckpt 0
                cos = [float(H[i] @ ref[i] / np.linalg.norm(H[i]) / np.linalg.norm(ref[i])) for i in range(len(NATIVE_LAYERS))]
                checks.append((s, n, cos))
            else:
                np.savez(OUT / f"{s}.npz", H=H.astype(np.float16), prompt_tokens=n, ms=ms)
            done[0] += 1
            if done[0] % 50 == 0:
                el = time.time() - t0
                print(json.dumps({"done": done[0], "of": len(todo), "min": round(el / 60, 1),
                                  "eta_min": round(el / done[0] * (len(todo) - done[0]) / 60, 1), "fails": len(fails)}), flush=True)

    urls = a.urls.split(",")
    await asyncio.gather(*[worker(u) for u in urls for _ in range(a.per_server)])
    await http.aclose()
    for s, n, cos in checks:
        print(s[:40], n, " ".join(f"L{l}:{c:.3f}" for l, c in zip(NATIVE_LAYERS, cos)))
    print(json.dumps({"finished": done[0], "fails": len(fails), "minutes": round((time.time() - t0) / 60, 1)}), flush=True)
    for s, e in fails[:10]:
        print("FAIL", s, e[:200])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--urls", required=True); p.add_argument("--per-server", type=int, default=2)
    p.add_argument("--limit", type=int, default=0); p.add_argument("--check", type=int, default=0)
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()
