"""Robust Qwen3-VL runner for VMMU evaluation via llama.cpp/OpenAI-compatible APIs."""

import base64
import io
import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Optional, Union
from PIL import Image


class Qwen3VLRunner:
    """Runner for Qwen3-VL Thinking/Instruct evaluation.
    
    Supports:
    1. llama_cpp: Local / remote llama-server (OpenAI-compatible /v1/chat/completions).
    2. api: OpenRouter / OpenAI / DashScope compatible multimodal API endpoints.
    3. local: Local Hugging Face transformers pipeline (when local VRAM >= 16GB).
    4. mock: Mock / Dry-run mode for pipeline verification and unit testing ONLY.
       (Must be explicitly set with mode='mock'; silent fallback is forbidden).
    """

    # Deterministic VMMU evaluation defaults.
    # Important: do NOT clamp max_output_tokens to 4096. Qwen3-VL-Thinking
    # can legitimately spend thousands of tokens in reasoning before emitting
    # a short final answer.
    DEFAULT_CONFIG = {
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 40,
        "presence_penalty": 0.0,
        "max_output_tokens": 16384,
        # llama.cpp accepts this request-level field when the server is not
        # started with a fixed --reasoning-budget.
        "thinking_budget_tokens": 12000,
        "seed": 3407,
        "request_timeout": 600,
        "retry_on_truncation": True,
        "fallback_thinking_budget_tokens": 15000,
    }

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-VL-8B-Thinking",
        backend_model_id: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
        mode: str = "llama_cpp",  # 'llama_cpp', 'api', 'local', 'mock', or 'auto'
        max_retries: int = 3,
        retry_delay: float = 2.0,
    ):
        # Research model name used in paper/thesis/reports
        self.model_name = model_name
        # Specific model ID required by backend endpoint (e.g., GGUF ID in llama-server)
        self.backend_model_id = backend_model_id
        
        self.config = {**self.DEFAULT_CONFIG, **(config or {})}
        self.api_key = (
            api_key
            or os.getenv("OPENROUTER_API_KEY")
            or os.getenv("OPENAI_API_KEY")
            or os.getenv("DASHSCOPE_API_KEY")
        )
        
        # Determine base_url
        if base_url:
            self.base_url = base_url.rstrip("/")
        elif os.getenv("LLAMA_SERVER_URL"):
            self.base_url = os.getenv("LLAMA_SERVER_URL", "").rstrip("/")
        elif os.getenv("OPENAI_BASE_URL"):
            self.base_url = os.getenv("OPENAI_BASE_URL", "").rstrip("/")
        else:
            self.base_url = "http://127.0.0.1:8080"

        self.mode = mode
        self.max_retries = max_retries
        self.retry_delay = retry_delay

        # Strict mode handling: Auto mode NEVER falls back silently to mock.
        if self.mode == "auto":
            if self._probe_llama_server():
                self.mode = "llama_cpp"
            elif self.api_key:
                self.mode = "api"
            else:
                raise RuntimeError(
                    "No valid inference backend available!\n"
                    f"- llama-server probed at '{self.base_url}' but did not respond.\n"
                    "- No API keys (OPENROUTER_API_KEY, OPENAI_API_KEY, DASHSCOPE_API_KEY) found.\n"
                    "Silent fallback to MockRunner is strictly disabled per research integrity rules.\n"
                    "If you intentionally want mock responses for offline testing, explicitly pass mode='mock'."
                )

        # Resolve the actual backend model ID advertised by llama-server.
        # This prevents benchmark records from reporting backend_model_id=null.
        if self.mode == "llama_cpp" and not self.backend_model_id:
            self.backend_model_id = self._resolve_backend_model_id()

    @property
    def is_mock(self) -> bool:
        """Helper property confirming whether mock runner is active."""
        return self.mode == "mock"

    def _resolve_backend_model_id(self, timeout: float = 5.0) -> str:
        """Resolve the actual model ID advertised by llama-server /v1/models."""
        models_url = (
            f"{self.base_url}/models"
            if self.base_url.endswith("/v1")
            else f"{self.base_url}/v1/models"
        )
        headers = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(models_url, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            raise RuntimeError(
                "Could not resolve backend_model_id from llama-server. "
                f"GET {models_url} failed: {exc}"
            ) from exc

        models = data.get("data")
        if not isinstance(models, list) or not models:
            raise RuntimeError(
                f"llama-server returned no models from {models_url}: {data}"
            )

        first = models[0]
        model_id = first.get("id") if isinstance(first, dict) else None
        if not model_id:
            raise RuntimeError(
                f"llama-server model entry has no 'id': {first}"
            )

        return str(model_id)

    def _probe_llama_server(self, timeout: float = 2.0) -> bool:
        """Probes whether llama-server is active and healthy."""
        url = f"{self.base_url}/health"
        try:
            req = urllib.request.Request(url, method="GET")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        return False

    def check_health(self) -> Dict[str, Any]:
        """Performs a health check on the active backend and returns diagnostic info."""
        if self.mode == "mock":
            return {"status": "ok", "mode": "mock", "message": "Mock runner active."}

        if self.mode in ("llama_cpp", "api"):
            health_url = f"{self.base_url}/health"
            models_url = (
                f"{self.base_url}/v1/models"
                if not self.base_url.endswith("/v1")
                else f"{self.base_url}/models"
            )
            headers = {}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"

            # Try /health
            try:
                req = urllib.request.Request(health_url, headers=headers, method="GET")
                with urllib.request.urlopen(req, timeout=5) as resp:
                    raw = resp.read().decode("utf-8")
                    data = json.loads(raw) if raw else {}
                    return {
                        "status": "ok",
                        "endpoint": health_url,
                        "response": data,
                        "mode": self.mode,
                        "research_model_name": self.model_name,
                        "backend_model_id": self.backend_model_id,
                    }
            except Exception as e_health:
                # Try /v1/models as fallback health check
                try:
                    req = urllib.request.Request(models_url, headers=headers, method="GET")
                    with urllib.request.urlopen(req, timeout=5) as resp:
                        models_data = json.loads(resp.read().decode("utf-8"))
                        return {
                            "status": "ok",
                            "endpoint": models_url,
                            "models": models_data,
                            "mode": self.mode,
                            "research_model_name": self.model_name,
                            "backend_model_id": self.backend_model_id,
                        }
                except Exception as e_models:
                    return {
                        "status": "error",
                        "mode": self.mode,
                        "base_url": self.base_url,
                        "health_error": str(e_health),
                        "models_error": str(e_models),
                    }

        return {"status": "unknown", "mode": self.mode}

    @staticmethod
    def encode_image_base64(image: Union[Image.Image, bytes, str]) -> str:
        """Convert an image to a data URI without unnecessary lossy JPEG recompression."""
        if isinstance(image, str):
            if not os.path.exists(image):
                return image
            with open(image, "rb") as f:
                raw = f.read()
            ext = os.path.splitext(image)[1].lower()
            mime = {
                ".jpg": "image/jpeg",
                ".jpeg": "image/jpeg",
                ".png": "image/png",
                ".webp": "image/webp",
                ".gif": "image/gif",
            }.get(ext, "application/octet-stream")
            return f"data:{mime};base64,{base64.b64encode(raw).decode('utf-8')}"

        if isinstance(image, bytes):
            # VMMU images are generally PNG/JPEG. Keep bytes untouched and
            # use JPEG only as a conservative fallback when MIME is unknown.
            return f"data:image/jpeg;base64,{base64.b64encode(image).decode('utf-8')}"

        if isinstance(image, Image.Image):
            buffer = io.BytesIO()
            if image.mode not in ("RGB", "RGBA"):
                image = image.convert("RGB")
            image.save(buffer, format="PNG", optimize=True)
            encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
            return f"data:image/png;base64,{encoded}"

        raise ValueError(f"Unsupported image type: {type(image)}")

    def generate(self, model_input: Dict[str, Any]) -> Dict[str, Any]:
        """Generates raw model response and execution metadata from clean model input.
        
        Args:
            model_input: Dict containing 'prompt' and optional 'image' (Clean Input Contract).
        Returns:
            Dict containing:
                - content: Raw string response generated by the model.
                - prompt_tokens: Number of prompt tokens.
                - completion_tokens: Number of generated tokens.
                - total_tokens: Total tokens consumed.
                - latency_ms: Execution time in milliseconds.
        """
        prompt = model_input.get("prompt", "")
        image = model_input.get("image")

        if self.mode == "mock":
            return self._mock_generate(prompt)

        # Retry loop for robust network / server handling
        last_error = None
        for attempt in range(self.max_retries):
            try:
                if self.mode == "llama_cpp":
                    result = self._call_llama_cpp(image, prompt)
                    if (
                        result.get("truncated")
                        and self.config.get("retry_on_truncation", True)
                        and self.config.get("fallback_thinking_budget_tokens")
                        and int(self.config.get("fallback_thinking_budget_tokens"))
                        > int(self.config.get("thinking_budget_tokens", 0))
                    ):
                        # One adaptive retry only. This handles rare difficult
                        # VMMU items without doubling latency for every sample.
                        result = self._call_llama_cpp(
                            image,
                            prompt,
                            thinking_budget_tokens=int(
                                self.config["fallback_thinking_budget_tokens"]
                            ),
                        )
                        result["adaptive_retry"] = True
                    else:
                        result["adaptive_retry"] = False
                    return result
                if self.mode == "api":
                    return self._call_api(image, prompt)
                if self.mode == "local":
                    return self._call_local(image, prompt)
            except Exception as e:
                last_error = e
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay * (2 ** attempt))
                else:
                    raise RuntimeError(
                        f"Inference failed after {self.max_retries} attempts: {e}"
                    ) from last_error

        raise ValueError(f"Unsupported runner mode: {self.mode}")

    def _mock_generate(self, prompt: str) -> Dict[str, Any]:
        """Generates deterministic mock response formatted with curly braces for pipeline tests."""
        content = (
            "Dựa vào hình ảnh và câu hỏi được cung cấp, ta phân tích từng phương án và chọn đáp án chính xác.\n"
            "Kết luận: Đáp án đúng là {A}."
        )
        return {
            "content": content,
            "reasoning_content": "",
            "finish_reason": "stop",
            "truncated": False,
            "reasoning_budget_tokens": self.config.get("thinking_budget_tokens"),
            "reasoning_tokens": 0,
            "prompt_tokens": 128,
            "completion_tokens": 36,
            "total_tokens": 164,
            "latency_ms": 15.0,
            "adaptive_retry": False,
        }

    def _build_payload(self, image: Any, prompt: str, *, thinking_budget_tokens: Optional[int] = None) -> Dict[str, Any]:
        """Construct an OpenAI-compatible multimodal chat-completions payload."""
        content = []
        if image is not None:
            image_data_uri = self.encode_image_base64(image)
            content.append({
                "type": "image_url",
                "image_url": {"url": image_data_uri},
            })

        content.append({
            "type": "text",
            "text": prompt,
        })

        payload = {
            "model": self.backend_model_id or self.model_name,
            "messages": [
                {
                    "role": "user",
                    "content": content,
                }
            ],
            "temperature": self.config.get("temperature", 0.0),
            "top_p": self.config.get("top_p", 1.0),
            "max_tokens": int(self.config.get("max_output_tokens", 16384)),
        }

        top_k = self.config.get("top_k")
        if top_k is not None:
            payload["top_k"] = int(top_k)

        # llama.cpp supports request-level thinking_budget_tokens when the
        # server itself was not started with a fixed --reasoning-budget.
        budget = thinking_budget_tokens
        if budget is None:
            budget = self.config.get("thinking_budget_tokens")
        if budget is not None:
            payload["thinking_budget_tokens"] = int(budget)

        if "seed" in self.config and self.config["seed"] is not None:
            payload["seed"] = self.config["seed"]

        return payload

    def _call_llama_cpp(self, image: Any, prompt: str, *, thinking_budget_tokens: Optional[int] = None) -> Dict[str, Any]:
        """Invoke llama-server and preserve reasoning/truncation diagnostics."""
        endpoint = (
            f"{self.base_url}/chat/completions"
            if self.base_url.endswith("/v1")
            else f"{self.base_url}/v1/chat/completions"
        )
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = self._build_payload(
            image,
            prompt,
            thinking_budget_tokens=thinking_budget_tokens,
        )
        data_bytes = json.dumps(payload).encode("utf-8")

        start_time = time.perf_counter()
        req = urllib.request.Request(
            endpoint,
            data=data_bytes,
            headers=headers,
            method="POST",
        )

        timeout = float(self.config.get("request_timeout", 600))
        with urllib.request.urlopen(req, timeout=timeout) as response:
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            res_json = json.loads(response.read().decode("utf-8"))

        choice = res_json.get("choices", [{}])[0]
        message = choice.get("message", {}) or {}
        content = message.get("content") or ""
        reasoning_content = message.get("reasoning_content") or ""
        finish_reason = choice.get("finish_reason")

        usage = res_json.get("usage", {}) or {}
        prompt_tokens = usage.get("prompt_tokens", 0)
        completion_tokens = usage.get("completion_tokens", 0)
        total_tokens = usage.get("total_tokens", prompt_tokens + completion_tokens)

        completion_details = usage.get("completion_tokens_details") or {}
        reasoning_tokens = completion_details.get("reasoning_tokens")

        # A Thinking model can be cut off after exhausting its reasoning
        # budget before it emits the final answer. This must not be silently
        # converted into an ordinary wrong-answer case.
        effective_budget = thinking_budget_tokens
        if effective_budget is None:
            effective_budget = self.config.get("thinking_budget_tokens")
        truncated = finish_reason in {"length", "max_tokens"}
        if (
            not content
            and effective_budget is not None
            and completion_tokens >= int(effective_budget)
        ):
            truncated = True

        return {
            "content": content,
            "reasoning_content": reasoning_content,
            "finish_reason": finish_reason,
            "truncated": truncated,
            "reasoning_budget_tokens": effective_budget,
            "reasoning_tokens": reasoning_tokens,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "latency_ms": latency_ms,
            "backend_model_id": self.backend_model_id,
            "research_model_name": self.model_name,
            "raw_response": res_json,
        }

    def _call_api(self, image: Any, prompt: str) -> Dict[str, Any]:
        """Invoke an external OpenAI-compatible API endpoint."""
        endpoint = (
            f"{self.base_url}/chat/completions"
            if self.base_url.endswith("/v1")
            else f"{self.base_url}/v1/chat/completions"
        )
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        payload = self._build_payload(image, prompt)
        data_bytes = json.dumps(payload).encode("utf-8")

        start_time = time.perf_counter()
        req = urllib.request.Request(
            endpoint,
            data=data_bytes,
            headers=headers,
            method="POST",
        )
        timeout = float(self.config.get("request_timeout", 600))
        with urllib.request.urlopen(req, timeout=timeout) as response:
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            res_json = json.loads(response.read().decode("utf-8"))

        choice = res_json.get("choices", [{}])[0]
        message = choice.get("message", {}) or {}
        content = message.get("content") or ""
        reasoning_content = message.get("reasoning_content") or ""
        finish_reason = choice.get("finish_reason")

        usage = res_json.get("usage", {}) or {}
        prompt_tokens = usage.get("prompt_tokens", 0)
        completion_tokens = usage.get("completion_tokens", 0)
        total_tokens = usage.get("total_tokens", prompt_tokens + completion_tokens)
        completion_details = usage.get("completion_tokens_details") or {}

        return {
            "content": content,
            "reasoning_content": reasoning_content,
            "finish_reason": finish_reason,
            "truncated": finish_reason in {"length", "max_tokens"},
            "reasoning_budget_tokens": payload.get("thinking_budget_tokens"),
            "reasoning_tokens": completion_details.get("reasoning_tokens"),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "latency_ms": latency_ms,
            "raw_response": res_json,
        }

    def _call_local(self, image: Any, prompt: str) -> Dict[str, Any]:
        """Local transformers inference fallback."""
        raise NotImplementedError(
            "Local 8B VLM execution requires >= 16GB VRAM. Use mode='llama_cpp', mode='api', or mode='mock'."
        )
