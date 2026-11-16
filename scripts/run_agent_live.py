"""Run the ViEGA agent LIVE (docs/agent_live_prereg.md) on Kaggle T4 x2.

GPU 1 first runs the perception process (scripts/agent_sensor.py, Qwen3-VL-8B-Thinking NF4) over the queue in order; GPU 0
serves Qwen3-VL-8B-Thinking Q4_K_M (llama-server, `--parallel` slots) from the start. Each worker takes the next question,
waits for its percept, and runs ViEGAAgent.solve: plan -> think with the chosen budget (streamed, the server stops at b tokens)
-> self-check -> Gemini tool if needed. When perception has covered the whole queue, GPU 1 becomes a second llama-server and
more workers join. Every episode (all steps, timestamps, forecasts) goes to <out>/episodes.jsonl, every Qwen call to
<out>/qwen_records.jsonl. Restartable (skips questions already in episodes.jsonl).

python scripts/run_agent_live.py --queue Q.tsv --agent-dir D --gemini G.json --out OUT --server-bin llama-server \
    --model M.gguf --mmproj P.gguf --deadline-h 3.6
Local test without GPU: --mock (a fake llama-server replays stored E11 traces; percepts must already exist in <out>).

Second live run (docs/agent_live2_prereg.md), orchestrated from the local machine against the patched servers on Modal:
python scripts/run_agent_live.py --queue Q.tsv --agent-dir results/thesis/viega/agent_native --cross-fit --sense server \
    --gemini live --gemini-cap 0.5 --urls https://...-serve0.modal.run,https://...-serve1.modal.run --out OUT --seed 3411 \
    --deadline-h 12
  --sense server : percepts from the thinking server's own prefill (ServerSense), logged to <out>/percepts.jsonl
  --cross-fit    : <agent-dir>/fold{0,1}; each question is answered by the agent whose memory/prices never saw it (folds.json)
  --gemini live  : real Gemini calls from this machine (GEMINI_API_KEY from .env via load_model_specs, never sent to the servers), hard USD cap,
                   logged to <out>/gemini_records.jsonl
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
import urllib.request
from dataclasses import asdict
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.thesis import agent as ag  # noqa: E402
from src.thesis import data  # noqa: E402
from src.thesis.agent_live import GeminiLive, LiveTools, PerceptFile, ServerSense  # noqa: E402


def start_server(a, gpu: int, port: int, log_dir: Path) -> subprocess.Popen:
    cmd = [a.server_bin, "-m", a.model, "--mmproj", a.mmproj, "-ngl", "99", "-fa", "on", "--ctx-size", str(a.parallel * a.ctx),
           "--parallel", str(a.parallel), "-ctk", "f16", "-ctv", "f16", "--host", "127.0.0.1", "--port", str(port),
           "-n", "16384", "--seed", "3407", "--temp", "0"]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), LD_LIBRARY_PATH=a.libpath + ":" + os.environ.get("LD_LIBRARY_PATH", ""))
    return subprocess.Popen(cmd, env=env, stdout=open(log_dir / f"server_{port}.log", "w"), stderr=subprocess.STDOUT)


def wait_health(port: int, proc=None, tries: int = 600) -> None:
    for _ in range(tries):
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"server on {port} exited")
        try:
            if urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).status == 200:
                return
        except Exception:
            time.sleep(2)
    raise RuntimeError(f"server on {port} not healthy")


async def main_async(a) -> None:
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t_start = time.time(); deadline = t_start + a.deadline_h * 3600
    rows = [l.rstrip("\n").split("\t") for l in open(a.queue) if l.strip()]
    queue_ids = [r[0] for r in rows]
    ep_path, rec_path = out / "episodes.jsonl", out / "qwen_records.jsonl"
    done = {json.loads(l)["sid"] for l in open(ep_path)} if ep_path.exists() else set()
    if a.cross_fit:   # one agent per fold; probes are the same in both
        fold = json.load(open(Path(a.agent_dir) / "folds.json"))["fold"]
        agents = {f: ag.load_agent(Path(a.agent_dir) / f"fold{f}") for f in (0, 1)}
        probes, _, cfg = agents[0]
        planner_of = lambda s: agents[fold[s]][1]
        cfg = {"prices": {f"fold{f}": agents[f][2]["prices"] for f in (0, 1)}}
    else:
        probes, planner, cfg = ag.load_agent(Path(a.agent_dir))
        planner_of = lambda s: planner
    items = data.load_items([s for s in queue_ids if s not in done])
    cap = max((agents[0][1] if a.cross_fit else planner).grid)   # the memory's token cap (12,000 for both live runs)
    params = {"temperature": 0.6, "top_p": 0.95, "top_k": 40, "seed": a.seed, "thinking_budget_tokens": cap}
    headers = {}
    if a.sense == "server":
        tok = os.environ.get("VIEGA_LLAMA_TOKEN") or (Path(__file__).resolve().parents[2] / "ext" / ".viega_llama_token").read_text().strip()
        headers["Authorization"] = f"Bearer {tok}"
    http = httpx.AsyncClient(timeout=httpx.Timeout(3600.0, connect=60.0), headers=headers)
    perc_log, gem_rec = [], []
    n_layers = len(json.load(open(Path(a.agent_dir) / ("fold0" if a.cross_fit else "") / "agent.json")).get("state_layers") or ag.STATE_LAYERS)
    if a.gemini == "live":
        from src.thesis.client import ChatClient, CostTracker, load_model_specs
        tracker = CostTracker(cap_usd=a.gemini_cap, ledger=out / "gemini_spend.jsonl", budget="agent_live2")
        gclient = ChatClient(load_model_specs()["gemini_flash"], tracker)
        gemini = GeminiLive(items, gclient, gem_rec)
    else:
        gemini = json.load(open(a.gemini, encoding="utf-8"))
    percepts = PerceptFile(out / "percepts.jsonl", lambda: a._sensor is None or a._sensor.poll() is None or a._sensor.returncode == 0)
    todo = asyncio.Queue()
    for s in queue_ids:
        if s not in done:
            todo.put_nowait(s)
    lock = asyncio.Lock(); stats = {"done": len(done), "started": 0}
    print(json.dumps({"queue": len(queue_ids), "already": len(done), "prices": cfg["prices"], "seed": a.seed}), flush=True)

    async def worker(url: str, wid: str) -> None:
        records = []
        sense = ServerSense(url, items, probes, params, http, n_layers, perc_log) if a.sense == "server" else percepts
        tools = LiveTools(url, items, sense, gemini, params, http, records)
        while True:
            if time.time() > deadline - a.margin_min * 60:
                return
            try:
                sid = todo.get_nowait()
            except asyncio.QueueEmpty:
                return
            stats["started"] += 1
            agent = ag.ViEGAAgent(planner_of(sid), tools, exclude_self=True)
            try:
                ep = await agent.solve(sid)
                row = {**asdict(ep), "worker": wid, "server": url, "wall_start": time.time() - ep.seconds - t_start}
            except Exception as e:  # keep going; the scorer counts failures
                row = {"sid": sid, "error": repr(e), "worker": wid, "server": url}
            async with lock:
                with open(ep_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                for buf, path in ((records, rec_path), (perc_log, out / "percepts.jsonl" if a.sense == "server" else None),
                                  (gem_rec, out / "gemini_records.jsonl")):
                    if buf and path is not None:
                        with open(path, "a", encoding="utf-8") as f:
                            for r in buf:
                                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                        buf.clear()
                stats["done"] += 1
                if stats["done"] % 10 == 0:
                    print(json.dumps({"done": stats["done"], "min": round((time.time() - t_start) / 60, 1), "last": sid[:40],
                                      "budget": row.get("budget"), "source": row.get("source")}), flush=True)

    urls0 = [u for u in a.urls.split(",")] if a.urls else ["http://127.0.0.1:8080"]
    tasks = [asyncio.create_task(worker(urls0[0], f"g0w{i}")) for i in range(a.parallel)]
    for j, u in enumerate(urls0[1:], 1):   # existing remote servers: all join at once
        tasks += [asyncio.create_task(worker(u, f"g{j}w{i}")) for i in range(a.parallel)]

    async def second_gpu() -> None:
        # GPU 1 joins once perception has covered the whole queue (sensor process exited cleanly)
        if a.mock or a.gpus < 2 or a.urls:
            return
        if a._sensor is not None:
            while a._sensor.poll() is None:
                await asyncio.sleep(10)
                if time.time() > deadline - a.margin_min * 60:
                    return
            print(json.dumps({"sensor_exit": a._sensor.returncode, "min": round((time.time() - t_start) / 60, 1)}), flush=True)
            if a._sensor.returncode != 0:
                return
        proc = start_server(a, 1, 8081, out)
        await asyncio.get_running_loop().run_in_executor(None, wait_health, 8081, proc)
        a._procs.append(proc)
        print(json.dumps({"gpu1_server": "ready", "min": round((time.time() - t_start) / 60, 1)}), flush=True)
        tasks.extend(asyncio.create_task(worker("http://127.0.0.1:8081", f"g1w{i}")) for i in range(a.parallel))

    g1 = asyncio.create_task(second_gpu())
    while True:
        await asyncio.sleep(5)
        alive = [t for t in tasks if not t.done()]
        if not alive and (g1.done() or todo.empty()):
            break
        if time.time() > deadline:
            for t in alive:
                t.cancel()
            print("hard deadline", flush=True)
            break
    g1.cancel()
    await http.aclose()
    if a.gemini == "live":
        await gclient.aclose()
    print(json.dumps({"finished": stats["done"], "of": len(queue_ids), "minutes": round((time.time() - t_start) / 60, 1)}), flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--queue", required=True); p.add_argument("--agent-dir", required=True)
    p.add_argument("--out", required=True); p.add_argument("--deadline-h", type=float, default=3.6); p.add_argument("--margin-min", type=float, default=15)
    p.add_argument("--server-bin", default="llama-server"); p.add_argument("--libpath", default="")
    p.add_argument("--model", default=""); p.add_argument("--mmproj", default="")
    p.add_argument("--parallel", type=int, default=2); p.add_argument("--ctx", type=int, default=18432); p.add_argument("--gpus", type=int, default=2)
    p.add_argument("--seed", type=int, default=3410)
    p.add_argument("--sensor-cmd", default="", help="perception command (run on GPU 1); empty = percepts already in <out>")
    p.add_argument("--urls", default="", help="use existing servers instead of starting them (comma list)")
    p.add_argument("--mock", action="store_true")
    p.add_argument("--sense", choices=["file", "server"], default="file")
    p.add_argument("--cross-fit", action="store_true")
    p.add_argument("--gemini", default="", help="stored answers JSON, or 'live'")
    p.add_argument("--gemini-cap", type=float, default=0.5)
    a = p.parse_args()
    a._procs, a._sensor = [], None
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    try:
        if a.sensor_cmd:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="1" if a.gpus > 1 else "0", VMMU_QUANT="nf4")
            a._sensor = subprocess.Popen(a.sensor_cmd, shell=True, env=env, stdout=open(out / "sensor.log", "a"), stderr=subprocess.STDOUT)
        if not a.urls:
            proc = start_server(a, 0, 8080, out); a._procs.append(proc); wait_health(8080, proc)
            print("gpu0 server ready", flush=True)
        asyncio.run(main_async(a))
    finally:
        for pr in a._procs:
            pr.terminate()
        if a._sensor is not None and a._sensor.poll() is None:
            a._sensor.terminate()


if __name__ == "__main__":
    main()
