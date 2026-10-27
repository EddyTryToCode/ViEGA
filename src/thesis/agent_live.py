"""Live tools for the ViEGA agent (src/thesis/agent.py), docs/agent_live_prereg.md.

  sense       : percepts written by the perception process (scripts/agent_sensor.py: Qwen3-VL-8B-Thinking NF4 on its own GPU,
                one prefill over page + question, two probes on the last prompt token); the agent waits until its question
                has been perceived.
  think       : Qwen3-VL-8B-Thinking Q4_K_M on llama-server, streamed; the agent's budget is the request's max_tokens, so the
                server stops the trace exactly at b tokens (same rule as the replay: finished iff completion_tokens <= b).
  ask_gemini  : Gemini 3.8 Flash answers to the same questions, served from the stored responses of E4/gemini_flash
                (MMMU-Pro) and results/frontier (VMMU); latency is the recorded one. No API key leaves the local machine.

Second live run (docs/agent_live2_prereg.md) replaces the two stand-ins:
  ServerSense : the patched llama-server (patches/llama-b11053-viega-hidden.patch) returns the layer states of the last
                prompt token of the very prefill that thinks ("viega_hidden"); probes fitted on these native states score it.
                The prefill is a 1-token request; the thinking request that follows reuses it from the slot's prompt cache.
  GeminiLive  : a real Gemini 3.8 Flash call from the local machine (same model spec and prompt as E4/gemini_flash),
                under a hard USD cap.
"""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import httpx
import numpy as np

from src.evaluation.scorer import check_answer_correctness, extract_answer_from_text
from src.thesis.agent import Percept, ThinkResult, ToolResult
from src.thesis.client import to_data_uri
from src.thesis.data import Item


class PerceptFile:
    """Tail of percepts.jsonl written by the perception process."""

    def __init__(self, path: Path, alive: Callable[[], bool] = lambda: True):
        self.path, self.seen, self._pos, self.alive = Path(path), {}, 0, alive

    def poll(self) -> None:
        if not self.path.exists():
            return
        with open(self.path, encoding="utf-8") as f:
            f.seek(self._pos)
            while True:
                line = f.readline()
                if not line or not line.endswith("\n"):
                    break
                self._pos = f.tell()
                r = json.loads(line)
                self.seen[r["sid"]] = r

    async def get(self, sid: str, timeout_s: float = 7200.0) -> Percept:
        t0 = time.time()
        while True:
            self.poll()
            if sid in self.seen:
                r = self.seen[sid]
                return Percept(sid, float(r["r_loop"]), float(r["r_wrong"]), float(r.get("ms", 0.0)))
            if time.time() - t0 > timeout_s:
                raise TimeoutError(f"no percept for {sid}")
            if not self.alive():
                self.poll()
                if sid not in self.seen:
                    raise RuntimeError(f"perception process stopped before {sid}")
                continue
            await asyncio.sleep(1.0)


def hidden_payload(item: Item, params: Dict[str, Any]) -> Dict[str, Any]:
    """Prefill-only request (1 token, not streamed): the patched server attaches viega_hidden to the final response."""
    return think_payload(item, params, 1, False)


class ServerSense:
    """Percepts from the thinking engine itself: probes on the hidden states the patched llama-server returns."""

    def __init__(self, url: str, items: Dict[str, Item], probes: Dict[str, Any], params: Dict[str, Any], http: httpx.AsyncClient,
                 n_layers: int, log: Optional[List[Dict[str, Any]]] = None):
        self.url, self.items, self.probes, self.params, self.http, self.n_layers = url, items, probes, params, http, n_layers
        self.log = log if log is not None else []

    async def states(self, sid: str) -> tuple:
        t0 = time.perf_counter()
        resp = await self.http.post(f"{self.url}/chat/completions", json=hidden_payload(self.items[sid], self.params))
        resp.raise_for_status(); d = resp.json()
        h = d.get("viega_hidden")
        if not h:
            raise RuntimeError(f"server returned no viega_hidden for {sid} (unpatched server or VIEGA_CAPTURE_LAYERS unset?)")
        H = np.asarray(h, np.float32).reshape(self.n_layers, -1)
        return H, (time.perf_counter() - t0) * 1000.0, int((d.get("usage") or {}).get("prompt_tokens") or 0)

    async def get(self, sid: str) -> Percept:
        H, ms, n_prompt = await self.states(sid)
        p = Percept(sid, self.probes["loop"](H), self.probes["wrong"](H), ms)
        self.log.append({"sid": sid, "r_loop": p.r_loop, "r_wrong": p.r_wrong, "ms": ms, "prompt_tokens": n_prompt, "server": self.url})
        return p


class GeminiLive:
    """Real Gemini calls (model spec "gemini_flash", prompt C0 = page image + question, as E4/gemini_flash)."""

    def __init__(self, items: Dict[str, Item], client, records: List[Dict[str, Any]]):
        self.items, self.client, self.records = items, client, records

    async def ask(self, sid: str) -> ToolResult:
        from src.thesis.prompts import Prompt
        item = self.items[sid]
        r = await self.client.chat(Prompt(text=item.prompt, images=[item.page_image], condition="C0"))
        parsed = extract_answer_from_text(r.content)
        ok = bool(check_answer_correctness(parsed, item.ground_truth, is_multiple_choice=item.multiple_question)) if parsed is not None else False
        self.records.append({"sample_id": sid, "parsed_answer": parsed, "is_correct": ok, "raw_output": r.content,
                             "finish_reason": r.finish_reason, "latency_ms": r.latency_ms, "cost_usd": r.cost_usd,
                             "prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens, "attempts": r.attempts,
                             "model": r.model_reported})
        return ToolResult(parsed, r.latency_ms / 1000.0)


def think_payload(item: Item, params: Dict[str, Any], max_tokens: int, stream: bool) -> Dict[str, Any]:
    content = [{"type": "image_url", "image_url": {"url": to_data_uri(item.page_image)}}, {"type": "text", "text": item.prompt}]
    p = {"model": "qwen3-vl-8b-thinking", "messages": [{"role": "user", "content": content}], **params, "max_tokens": int(max_tokens)}
    if stream:
        p.update({"stream": True, "stream_options": {"include_usage": True}})
    return p


async def stream_chat(http: httpx.AsyncClient, url: str, payload: Dict[str, Any], on_token: Callable[[int], None]) -> Dict[str, Any]:
    """POST a streamed chat completion to llama-server; returns content, reasoning, finish_reason, usage, timings, n_events."""
    out = {"content": "", "reasoning": "", "finish_reason": None, "usage": {}, "timings": None, "n_events": 0}
    async with http.stream("POST", f"{url}/chat/completions", json=payload) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                piece_r = d.get("reasoning_content") or d.get("reasoning") or ""
                piece_c = d.get("content") or ""
                if piece_r or piece_c:
                    out["reasoning"] += piece_r; out["content"] += piece_c; out["n_events"] += 1
                    on_token(out["n_events"])
                if ch.get("finish_reason"):
                    out["finish_reason"] = ch["finish_reason"]
            if ev.get("usage"):
                out["usage"] = ev["usage"]
            if ev.get("timings"):
                out["timings"] = ev["timings"]
    return out


class LiveTools:
    """One instance per worker (bound to one llama-server)."""

    def __init__(self, url: str, items: Dict[str, Item], percepts: PerceptFile, gemini: Dict[str, Dict[str, Any]],
                 params: Dict[str, Any], http: httpx.AsyncClient, records: List[Dict[str, Any]]):
        self.url, self.items, self.percepts, self.gemini, self.params, self.http, self.records = url, items, percepts, gemini, params, http, records

    async def sense(self, sid: str) -> Percept:
        return await self.percepts.get(sid)   # PerceptFile (first run) or ServerSense (second run)

    async def think(self, sid: str, max_tokens: int, on_progress: Callable[[int], None]) -> ThinkResult:
        item = self.items[sid]; t0 = time.perf_counter()
        mode = "stream"
        try:
            r = await stream_chat(self.http, self.url, think_payload(item, self.params, max_tokens, True), on_progress)
        except httpx.HTTPStatusError:   # e.g. stream_options not accepted: stream without it
            pl = think_payload(item, self.params, max_tokens, True); pl.pop("stream_options", None); mode = "stream-noopt"
            try:
                r = await stream_chat(self.http, self.url, pl, on_progress)
            except httpx.HTTPStatusError:
                r = {"n_events": 0}
        if r["n_events"] == 0:   # fallback: same request without streaming
            resp = await self.http.post(f"{self.url}/chat/completions", json=think_payload(item, self.params, max_tokens, False))
            resp.raise_for_status(); d = resp.json(); ch = (d.get("choices") or [{}])[0]; msg = ch.get("message") or {}
            r = {"content": msg.get("content") or "", "reasoning": msg.get("reasoning_content") or "", "finish_reason": ch.get("finish_reason"),
                 "usage": d.get("usage") or {}, "timings": d.get("timings"), "n_events": 0}
            mode = "plain"
        sec = time.perf_counter() - t0
        tokens = int((r["usage"] or {}).get("completion_tokens") or (r["timings"] or {}).get("predicted_n") or r["n_events"])
        finished = r["finish_reason"] == "stop"
        parsed = extract_answer_from_text(r["content"]) if finished else None
        self.records.append({
            "sample_id": sid, "subject": item.subject, "ground_truth": item.ground_truth, "parsed_answer": parsed,
            "is_correct": bool(check_answer_correctness(parsed, item.ground_truth, is_multiple_choice=item.multiple_question)) if parsed is not None else False,
            "finish_reason": r["finish_reason"], "max_tokens": int(max_tokens), "completion_tokens": tokens, "n_stream_events": r["n_events"],
            "prompt_tokens": int((r["usage"] or {}).get("prompt_tokens") or 0), "raw_output": r["content"], "reasoning_content": r["reasoning"],
            "timings": r["timings"], "latency_ms": sec * 1000.0, "mode": mode, "params": self.params, "server": self.url,
        })
        return ThinkResult(parsed, tokens, finished, sec)

    async def ask_gemini(self, sid: str) -> ToolResult:
        if isinstance(self.gemini, GeminiLive):
            return await self.gemini.ask(sid)
        g = self.gemini[sid]
        return ToolResult(g.get("answer"), float(g.get("latency_s") or 0.0))
