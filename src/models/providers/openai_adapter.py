"""OpenAI provider adapter supporting official SDK and zero-dependency REST fallback."""

import json
import random
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Optional
from PIL import Image

from src.models.providers.base import BaseProviderAdapter


class OpenAIAdapter(BaseProviderAdapter):
    """Adapter for OpenAI models on VMMU benchmark.
    
    Supports:
    - Official OpenAI Python SDK (`openai>=1.0.0`)
    - Zero-dependency REST fallback (`https://api.openai.com/v1/chat/completions`)
    - Multimodal input via base64 encoded data URI
    - Deterministic sampling (temperature=0.0)
    - Full token usage extraction and latency measurement
    - Exponential backoff with jitter
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.base_url = config.get("base_url", "https://api.openai.com/v1").rstrip("/")
        self._sdk_client = None
        self._sdk_type = None
        self._init_backend()

    def _init_backend(self):
        api_key = self.get_api_key()
        if not api_key:
            return

        try:
            from openai import OpenAI
            self._sdk_client = OpenAI(api_key=api_key, base_url=self.base_url)
            self._sdk_type = "openai-sdk"
        except ImportError:
            self._sdk_type = "rest"

    def send_request(
        self,
        image: Optional[Image.Image],
        prompt: str,
    ) -> Dict[str, Any]:
        """Executes inference request with exponential backoff and returns normalized record."""
        api_key = self.get_api_key()
        if not api_key:
            raise ValueError(
                f"Missing API key for OpenAI. Set environment variable '{self.api_key_env}'."
            )

        if self._sdk_client is None and self._sdk_type != "rest":
            self._init_backend()

        last_error = None
        for attempt in range(self.max_retries + 1):
            start_time = time.time()
            try:
                if self._sdk_type == "openai-sdk":
                    res = self._call_sdk(image, prompt)
                else:
                    res = self._call_rest(image, prompt, api_key)

                latency_ms = (time.time() - start_time) * 1000.0
                res["latency_ms"] = round(latency_ms, 2)
                return res

            except Exception as e:
                last_error = e
                err_msg = str(e).lower()
                is_retryable = any(
                    k in err_msg
                    for k in ["429", "rate_limit", "quota", "timeout", "500", "502", "503", "504", "overloaded"]
                )
                if attempt < self.max_retries and is_retryable:
                    sleep_time = (self.base_delay_s * (2 ** attempt)) + random.uniform(0.1, 1.0)
                    time.sleep(sleep_time)
                else:
                    break

        raise RuntimeError(
            f"OpenAI request failed after {self.max_retries + 1} attempts for model '{self.model_id}': {last_error}"
        )

    def _build_payload_messages(
        self,
        image: Optional[Image.Image],
        prompt: str,
    ) -> list:
        content_items = [{"type": "text", "text": prompt}]
        if image is not None:
            b64_str = self.encode_image_to_base64(image, format="PNG")
            content_items.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/png;base64,{b64_str}",
                    "detail": "high",
                },
            })
        return [{"role": "user", "content": content_items}]

    def _call_sdk(
        self,
        image: Optional[Image.Image],
        prompt: str,
    ) -> Dict[str, Any]:
        messages = self._build_payload_messages(image, prompt)

        kwargs = {
            "model": self.model_id,
            "messages": messages,
            "timeout": self.timeout_s,
        }

        # Handling reasoning / o-series vs standard chat models
        is_o_series = any(self.model_id.startswith(p) for p in ["o1", "o3", "o4"])
        if is_o_series:
            kwargs["max_completion_tokens"] = self.max_output_tokens
            reasoning_cfg = self.config.get("reasoning", {})
            effort = reasoning_cfg.get("effort")
            if effort:
                kwargs["reasoning_effort"] = effort
        else:
            kwargs["temperature"] = self.temperature
            kwargs["max_tokens"] = self.max_output_tokens

        response = self._sdk_client.chat.completions.create(**kwargs)

        content = ""
        if response.choices and len(response.choices) > 0:
            content = response.choices[0].message.content or ""

        usage = response.usage
        prompt_tokens = getattr(usage, "prompt_tokens", None) if usage else None
        completion_tokens = getattr(usage, "completion_tokens", None) if usage else None
        total_tokens = getattr(usage, "total_tokens", None) if usage else None

        return {
            "content": content,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "provider": self.provider_name,
            "model": self.model_id,
            "request_id": getattr(response, "id", None),
            "raw_response": {"id": getattr(response, "id", None)},
        }

    def _call_rest(
        self,
        image: Optional[Image.Image],
        prompt: str,
        api_key: str,
    ) -> Dict[str, Any]:
        url = f"{self.base_url}/chat/completions"
        messages = self._build_payload_messages(image, prompt)

        payload = {
            "model": self.model_id,
            "messages": messages,
        }

        is_o_series = any(self.model_id.startswith(p) for p in ["o1", "o3", "o4"])
        if is_o_series:
            payload["max_completion_tokens"] = self.max_output_tokens
        else:
            payload["temperature"] = self.temperature
            payload["max_tokens"] = self.max_output_tokens

        data_bytes = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data_bytes,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )

        with urllib.request.urlopen(req, timeout=self.timeout_s) as response:
            resp_json = json.loads(response.read().decode("utf-8"))

        content = ""
        choices = resp_json.get("choices", [])
        if choices:
            content = choices[0].get("message", {}).get("content", "") or ""

        usage = resp_json.get("usage", {})
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        total_tokens = usage.get("total_tokens")

        return {
            "content": content,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "provider": self.provider_name,
            "model": self.model_id,
            "request_id": resp_json.get("id"),
            "raw_response": {"id": resp_json.get("id")},
        }
