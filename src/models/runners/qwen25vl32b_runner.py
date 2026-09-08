"""Qwen2.5-VL-32B-Instruct runner for the VMMU baseline.

This module is intentionally separate from the existing Qwen3-VL-8B runner so the
8B research artifact remains untouched.
"""

import base64
import io
import json
import os
import time
import urllib.request
from typing import Any, Dict, Optional, Union

from PIL import Image


class Qwen25VL32BRunner:
    """Runner for Qwen2.5-VL-32B-Instruct on VMMU.

    Supports llama.cpp / OpenAI-compatible APIs and preserves the same clean-input
    contract and deterministic decoding configuration as the existing baseline.
    """

    DEFAULT_CONFIG = {
        "model": "Qwen/Qwen2.5-VL-32B-Instruct",
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 40,
        "presence_penalty": 0.0,
        "max_output_tokens": 4096,
        "seed": 3407,
    }

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-VL-32B-Instruct",
        backend_model_id: Optional[str] = "Qwen2.5-VL-32B-Instruct-Q4_K_M.gguf",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
        mode: str = "llama_cpp",
    ):
        self.model_name = model_name
        self.backend_model_id = backend_model_id
        self.config = {**self.DEFAULT_CONFIG, **(config or {})}
        self.config["model"] = self.model_name
        self.api_key = (
            api_key
            or os.getenv("OPENROUTER_API_KEY")
            or os.getenv("OPENAI_API_KEY")
            or os.getenv("DASHSCOPE_API_KEY")
        )

        if base_url:
            self.base_url = base_url.rstrip("/")
        elif os.getenv("LLAMA_SERVER_URL_32B"):
            self.base_url = os.getenv("LLAMA_SERVER_URL_32B", "").rstrip("/")
        else:
            self.base_url = "http://127.0.0.1:8081"

        self.mode = mode
        self.is_mock = self.mode == "mock"

        if self.mode == "auto":
            if self._probe_llama_server():
                self.mode = "llama_cpp"
                self.is_mock = False
            elif self.api_key:
                self.mode = "api"
                self.is_mock = False
            else:
                raise RuntimeError(
                    "No valid inference backend available for Qwen2.5-VL-32B. "
                    f"llama-server probed at '{self.base_url}', but no backend responded."
                )

    def _probe_llama_server(self, timeout: float = 2.0) -> bool:
        try:
            req = urllib.request.Request(f"{self.base_url}/health", method="GET")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status == 200
        except Exception:
            return False

    def check_health(self) -> Dict[str, Any]:
        if self.mode == "mock":
            return {
                "status": "ok",
                "mode": "mock",
                "research_model_name": self.model_name,
                "backend_model_id": self.backend_model_id,
            }

        health_url = f"{self.base_url}/health"
        models_url = f"{self.base_url}/v1/models"
        headers = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        try:
            req = urllib.request.Request(health_url, headers=headers, method="GET")
            with urllib.request.urlopen(req, timeout=5) as resp:
                raw = resp.read().decode("utf-8")
                return {
                    "status": "ok",
                    "endpoint": health_url,
                    "response": json.loads(raw) if raw else {},
                    "mode": self.mode,
                    "research_model_name": self.model_name,
                    "backend_model_id": self.backend_model_id,
                }
        except Exception as e_health:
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
                    "research_model_name": self.model_name,
                    "backend_model_id": self.backend_model_id,
                    "health_error": str(e_health),
                    "models_error": str(e_models),
                }

    @staticmethod
    def encode_image_base64(image: Union[Image.Image, bytes, str]) -> str:
        if isinstance(image, str):
            if os.path.exists(image):
                with open(image, "rb") as f:
                    encoded = base64.b64encode(f.read()).decode("utf-8")
                return f"data:image/jpeg;base64,{encoded}"
            return image

        if isinstance(image, bytes):
            return f"data:image/jpeg;base64,{base64.b64encode(image).decode('utf-8')}"

        if isinstance(image, Image.Image):
            buffer = io.BytesIO()
            if image.mode != "RGB":
                image = image.convert("RGB")
            image.save(buffer, format="JPEG", quality=90)
            encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
            return f"data:image/jpeg;base64,{encoded}"

        raise ValueError(f"Unsupported image type: {type(image)}")

    def generate(self, model_input: Dict[str, Any]) -> Dict[str, Any]:
        prompt = model_input.get("prompt", "")
        image = model_input.get("image")

        if self.mode == "mock":
            return self._mock_generate(prompt)
        if self.mode == "llama_cpp":
            return self._call_llama_cpp(image, prompt)
        if self.mode == "api":
            return self._call_api(image, prompt)
        if self.mode == "local":
            raise NotImplementedError(
                "Local transformers execution is intentionally unsupported for this 32B baseline; "
                "use llama_cpp or api."
            )
        raise ValueError(f"Unsupported runner mode: {self.mode}")

    def _mock_generate(self, prompt: str) -> Dict[str, Any]:
        return {
            "content": "Kết luận: {A}.",
            "prompt_tokens": 128,
            "completion_tokens": 4,
            "total_tokens": 132,
            "latency_ms": 15.0,
        }

    def _build_payload(self, image: Any, prompt: str) -> Dict[str, Any]:
        content = []
        if image is not None:
            content.append({
                "type": "image_url",
                "image_url": {"url": self.encode_image_base64(image)},
            })
        content.append({"type": "text", "text": prompt})

        payload = {
            "model": self.backend_model_id or self.model_name,
            "messages": [{"role": "user", "content": content}],
            "temperature": self.config.get("temperature", 0.0),
            "top_p": self.config.get("top_p", 1.0),
            "max_tokens": min(self.config.get("max_output_tokens", 4096), 4096),
        }
        if self.config.get("seed") is not None:
            payload["seed"] = self.config["seed"]
        return payload

    def _post(self, endpoint: str, payload: Dict[str, Any], timeout: int) -> Dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        data_bytes = json.dumps(payload).encode("utf-8")
        start_time = time.perf_counter()
        req = urllib.request.Request(endpoint, data=data_bytes, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as response:
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            result = json.loads(response.read().decode("utf-8"))

        choice = result.get("choices", [{}])[0]
        content = choice.get("message", {}).get("content", "")
        usage = result.get("usage", {})
        prompt_tokens = usage.get("prompt_tokens", 0)
        completion_tokens = usage.get("completion_tokens", 0)
        total_tokens = usage.get("total_tokens", prompt_tokens + completion_tokens)
        return {
            "content": content,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "latency_ms": latency_ms,
        }

    def _call_llama_cpp(self, image: Any, prompt: str) -> Dict[str, Any]:
        return self._post(f"{self.base_url}/v1/chat/completions", self._build_payload(image, prompt), 300)

    def _call_api(self, image: Any, prompt: str) -> Dict[str, Any]:
        endpoint = (
            f"{self.base_url}/chat/completions"
            if self.base_url.endswith("/v1")
            else f"{self.base_url}/v1/chat/completions"
        )
        return self._post(endpoint, self._build_payload(image, prompt), 120)
