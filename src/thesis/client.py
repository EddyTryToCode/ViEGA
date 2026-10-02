"""Async OpenAI-compatible chat client for llama-server, OpenRouter and Gemini (OpenAI endpoint).

- One code path for all backends: POST {base_url}/chat/completions.
- Images are sent as base64 data URIs with their original bytes (no recompression).
- Retries 429/5xx/timeouts with exponential backoff; other errors surface immediately.
- A shared CostTracker enforces a hard USD cap using provider-reported cost when available
  (OpenRouter ``usage.cost``) and configured per-token prices otherwise (0 for self-hosted).
- ``kind: mock`` exists for unit tests only and must be selected explicitly.
"""
from __future__ import annotations

import asyncio
import base64
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import yaml

from src.thesis import paths
from src.thesis.prompts import Prompt
from src.utils.env import load_env_file

RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 529}


class BudgetExceeded(RuntimeError):
    pass


def sniff_mime(data: bytes) -> str:
    if data.startswith(b"\x89PNG"):
        return "image/png"
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    return "image/png"


def to_data_uri(data: bytes) -> str:
    return f"data:{sniff_mime(data)};base64,{base64.b64encode(data).decode('ascii')}"


def normalize_base_urls(value: str, kind: str) -> str:
    """Comma-separated base URLs (one per llama-server); llama.cpp URLs get a '/v1' suffix if missing."""
    urls = [u.strip().rstrip("/") for u in value.split(",") if u.strip()]
    if kind == "llama_cpp":
        urls = [u if u.endswith("/v1") else f"{u}/v1" for u in urls]
    return ",".join(urls)


@dataclass
class ModelSpec:
    key: str
    backend: str
    kind: str
    base_url: str
    model_id: str
    api_key: Optional[str]
    params: Dict[str, Any]
    price_in_per_m: float = 0.0
    price_out_per_m: float = 0.0
    fallback_thinking_budget_tokens: Optional[int] = None
    max_concurrency: int = 8
    extra_headers: Dict[str, str] = field(default_factory=dict)


def load_model_specs(config_path: Optional[Path] = None) -> Dict[str, ModelSpec]:
    load_env_file(str(paths.BASE_DIR / ".env"))
    cfg = yaml.safe_load(open(config_path or paths.MODELS_CONFIG, "r", encoding="utf-8"))
    specs: Dict[str, ModelSpec] = {}
    for key, m in cfg["models"].items():
        b = cfg["backends"][m["backend"]]
        base_url = normalize_base_urls(os.path.expandvars(b["base_url"]), b.get("kind", "openai"))
        api_key = os.getenv(b["api_key_env"]) if b.get("api_key_env") else None
        specs[key] = ModelSpec(
            key=key,
            backend=m["backend"],
            kind=b.get("kind", "openai"),
            base_url=base_url,
            model_id=m["model_id"],
            api_key=api_key,
            params=dict(m.get("params", {})),
            price_in_per_m=float(m.get("price_in_per_m", 0.0)),
            price_out_per_m=float(m.get("price_out_per_m", 0.0)),
            fallback_thinking_budget_tokens=m.get("fallback_thinking_budget_tokens"),
            max_concurrency=int(m.get("max_concurrency", b.get("max_concurrency", 8))),
            extra_headers=dict(b.get("headers", {})),
        )
    return specs


@dataclass
class CostTracker:
    """Hard USD cap. With ``ledger`` set, spending persists across processes (append-only JSONL),
    so a budget such as the remaining Google credit cannot be exceeded by repeated runs."""

    cap_usd: float
    spent_usd: float = 0.0
    ledger: Optional[Path] = None
    budget: str = "default"

    def __post_init__(self) -> None:
        if self.ledger is not None and self.ledger.exists():
            import json

            with open(self.ledger, "r", encoding="utf-8") as f:
                self.spent_usd += sum(float(json.loads(l).get("usd", 0)) for l in f if l.strip() and json.loads(l).get("budget") == self.budget)

    def check(self) -> None:
        if self.spent_usd >= self.cap_usd:
            raise BudgetExceeded(f"Budget '{self.budget}': spent ${self.spent_usd:.4f} >= cap ${self.cap_usd:.2f}")

    def add(self, usd: float, model: str = "") -> None:
        usd = max(0.0, usd)
        self.spent_usd += usd
        if self.ledger is not None and usd > 0:
            import json

            self.ledger.parent.mkdir(parents=True, exist_ok=True)
            with open(self.ledger, "a", encoding="utf-8") as f:
                f.write(json.dumps({"ts": time.time(), "budget": self.budget, "model": model, "usd": usd}) + "\n")


@dataclass
class ChatResult:
    content: str
    reasoning: str
    finish_reason: Optional[str]
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: Optional[int]
    cost_usd: float
    latency_ms: float
    provider: Optional[str]
    model_reported: Optional[str]
    attempts: int
    raw_usage: Dict[str, Any]
    timings: Optional[Dict[str, Any]] = None  # llama.cpp per-request timings (prompt/decode tok/s)

    @property
    def truncated(self) -> bool:
        return self.finish_reason in {"length", "max_tokens"}


class ChatClient:
    def __init__(self, spec: ModelSpec, tracker: CostTracker, timeout_s: float = 900.0, max_retries: int = 5):
        self.spec = spec
        self.tracker = tracker
        self.max_retries = max_retries
        # One semaphore per server; requests are spread round-robin (e.g. two llama-servers on 2x T4).
        self._urls = spec.base_url.split(",")
        self._sems = [asyncio.Semaphore(spec.max_concurrency) for _ in self._urls]
        self._rr = 0
        headers = {"Content-Type": "application/json", **spec.extra_headers}
        if spec.api_key:
            headers["Authorization"] = f"Bearer {spec.api_key}"
        self._http = httpx.AsyncClient(timeout=httpx.Timeout(timeout_s, connect=30.0), headers=headers)

    async def aclose(self) -> None:
        await self._http.aclose()

    def build_payload(self, prompt: Prompt, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        content: List[Dict[str, Any]] = [{"type": "image_url", "image_url": {"url": to_data_uri(img)}} for img in prompt.images]
        content.append({"type": "text", "text": prompt.text})
        payload = {"model": self.spec.model_id, "messages": [{"role": "user", "content": content}]}
        payload.update(self.spec.params)
        payload.update(overrides or {})
        return payload

    def _cost(self, usage: Dict[str, Any]) -> float:
        """Provider-reported cost if present; else price x tokens, counting hidden thinking tokens
        (Gemini bills thoughts as output: total - prompt can exceed completion_tokens)."""
        if usage.get("cost") is not None:
            return float(usage["cost"])
        prompt = int(usage.get("prompt_tokens") or 0)
        out = max(int(usage.get("completion_tokens") or 0), int(usage.get("total_tokens") or 0) - prompt)
        return (prompt * self.spec.price_in_per_m + out * self.spec.price_out_per_m) / 1e6

    async def chat(self, prompt: Prompt, overrides: Optional[Dict[str, Any]] = None) -> ChatResult:
        self.tracker.check()
        if self.spec.kind == "mock":
            return await self._mock(prompt)
        payload = self.build_payload(prompt, overrides)
        slot = self._rr % len(self._urls)
        self._rr += 1
        url = f"{self._urls[slot]}/chat/completions"
        attempt = 0
        async with self._sems[slot]:
            while True:
                attempt += 1
                start = time.perf_counter()
                try:
                    resp = await self._http.post(url, json=payload)
                    if resp.status_code in RETRYABLE_STATUS and attempt <= self.max_retries:
                        await asyncio.sleep(min(60.0, 2 ** attempt + random.random()))
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                    if "error" in data and not data.get("choices"):
                        raise RuntimeError(f"Backend error: {data['error']}")
                    break
                except (httpx.TimeoutException, httpx.TransportError):
                    if attempt > self.max_retries:
                        raise
                    await asyncio.sleep(min(60.0, 2 ** attempt + random.random()))
        latency_ms = (time.perf_counter() - start) * 1000.0
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        usage = data.get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        cost = self._cost(usage)
        self.tracker.add(cost, self.spec.model_id)
        return ChatResult(
            content=msg.get("content") or "",
            reasoning=msg.get("reasoning_content") or msg.get("reasoning") or "",
            finish_reason=choice.get("finish_reason"),
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            reasoning_tokens=details.get("reasoning_tokens"),
            cost_usd=cost,
            latency_ms=latency_ms,
            provider=data.get("provider"),
            model_reported=data.get("model"),
            attempts=attempt,
            raw_usage=usage,
            timings=data.get("timings"),
        )

    async def _mock(self, prompt: Prompt) -> ChatResult:
        """Deterministic fake response for tests: answers {A} unless the prompt asks for numbers."""
        await asyncio.sleep(0)
        answer = "{1}" if "với số tương ứng" in prompt.text else "{A}"
        if prompt.condition == "tool-ocr":
            answer = '{"Text": "Câu hỏi giả", "Image description": "Mô tả giả"}'
        if prompt.condition == "tool-bbox":
            answer = '{"bbox_2d": [100, 200, 900, 800]}'
        return ChatResult(answer, "mock reasoning", "stop", 10 + len(prompt.images) * 100, 20, None, 0.0, 1.0, "mock", "mock", 1, {})
