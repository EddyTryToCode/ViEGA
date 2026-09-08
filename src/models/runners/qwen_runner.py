"""Model runner for Qwen3-VL-8B-Instruct conforming to official technical report specs and VMMU evaluation protocol."""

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
    """Runner for Qwen3-VL-8B-Instruct baseline evaluation.
    
    Supports:
    1. llama_cpp: Local / remote llama-server (OpenAI-compatible /v1/chat/completions).
    2. api: OpenRouter / OpenAI / DashScope compatible multimodal API endpoints.
    3. local: Local Hugging Face transformers pipeline (when local VRAM >= 16GB).
    4. mock: Mock / Dry-run mode for pipeline verification and unit testing ONLY.
       (Must be explicitly set with mode='mock'; silent fallback is forbidden).
    """

    # VMMU deterministic evaluation protocol configuration
    DEFAULT_CONFIG = {
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 40,
        "presence_penalty": 0.0,
        "max_output_tokens": 4096,
        "seed": 3407,
    }

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-VL-8B-Instruct",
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

    @property
    def is_mock(self) -> bool:
        """Helper property confirming whether mock runner is active."""
        return self.mode == "mock"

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
        """Converts PIL Image or image file to base64 data URI."""
        if isinstance(image, str):
            if os.path.exists(image):
                with open(image, "rb") as f:
                    return f"data:image/jpeg;base64,{base64.b64encode(f.read()).decode('utf-8')}"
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
                    return self._call_llama_cpp(image, prompt)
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
            "prompt_tokens": 128,
            "completion_tokens": 36,
            "total_tokens": 164,
            "latency_ms": 15.0,
        }

    def _build_payload(self, image: Any, prompt: str) -> Dict[str, Any]:
        """Constructs OpenAI-compatible multimodal chat completions payload."""
        content = []
        if image is not None:
            image_data_uri = self.encode_image_base64(image)
            content.append({
                "type": "image_url",
                "image_url": {"url": image_data_uri}
            })
        
        content.append({
            "type": "text",
            "text": prompt
        })

        payload = {
            "model": self.backend_model_id or self.model_name,
            "messages": [
                {
                    "role": "user",
                    "content": content
                }
            ],
            "temperature": self.config.get("temperature", 0.0),
            "top_p": self.config.get("top_p", 1.0),
            "max_tokens": min(self.config.get("max_output_tokens", 4096), 4096),
        }

        # llama.cpp and OpenAI seed for deterministic reproducibility
        if "seed" in self.config and self.config["seed"] is not None:
            payload["seed"] = self.config["seed"]

        return payload

    def _call_llama_cpp(self, image: Any, prompt: str) -> Dict[str, Any]:
        """Invokes llama-server OpenAI-compatible /v1/chat/completions endpoint."""
        endpoint = (
            f"{self.base_url}/chat/completions"
            if self.base_url.endswith("/v1")
            else f"{self.base_url}/v1/chat/completions"
        )
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = self._build_payload(image, prompt)
        data_bytes = json.dumps(payload).encode("utf-8")

        start_time = time.perf_counter()
        req = urllib.request.Request(
            endpoint,
            data=data_bytes,
            headers=headers,
            method="POST",
        )

        with urllib.request.urlopen(req, timeout=180) as response:
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            res_json = json.loads(response.read().decode("utf-8"))

        choice = res_json.get("choices", [{}])[0]
        content = choice.get("message", {}).get("content", "")
        usage = res_json.get("usage", {})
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

    def _call_api(self, image: Any, prompt: str) -> Dict[str, Any]:
        """Invokes OpenAI-compatible cloud API endpoint."""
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

        with urllib.request.urlopen(req, timeout=120) as response:
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            res_json = json.loads(response.read().decode("utf-8"))

        choice = res_json.get("choices", [{}])[0]
        content = choice.get("message", {}).get("content", "")
        usage = res_json.get("usage", {})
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

    def _call_local(self, image: Any, prompt: str) -> Dict[str, Any]:
        """Local transformers inference fallback."""
        raise NotImplementedError(
            "Local 8B VLM execution requires >= 16GB VRAM. Use mode='llama_cpp', mode='api', or mode='mock'."
        )
