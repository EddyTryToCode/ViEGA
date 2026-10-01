"""Base abstract adapter and utilities for Frontier API providers."""

import abc
import base64
import io
import os
import time
from typing import Any, Dict, Optional, Union
from PIL import Image

from src.utils.env import load_env_file

# Auto-load .env credentials
load_env_file()


class BaseProviderAdapter(abc.ABC):
    """Abstract interface for Frontier API model adapters.
    
    Upholds the Clean Input Contract:
    Only receives `image` (PIL or None) and `prompt` (Vietnamese question string).
    Never receives benchmark metadata, IDs, answers, or external tools.
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.provider_name = config.get("provider", "unknown")
        self.model_id = config.get("model_id", "")
        self.api_key_env = config.get("api_key_env", "")
        self.temperature = float(config.get("temperature", 0.0))
        self.max_output_tokens = int(config.get("max_output_tokens", 1024))
        self.timeout_s = float(config.get("timeout_s", 180))
        
        retry_cfg = config.get("retry", {})
        self.max_retries = int(retry_cfg.get("max_retries", 3))
        self.base_delay_s = float(retry_cfg.get("base_delay_s", 2.0))

    def get_api_key(self) -> Optional[str]:
        """Retrieves API key from environment variable."""
        if not self.api_key_env:
            return None
        return os.getenv(self.api_key_env)

    def validate_environment(self) -> Dict[str, Any]:
        """Validates whether required keys and libraries are present."""
        api_key = self.get_api_key()
        return {
            "provider": self.provider_name,
            "model_id": self.model_id,
            "api_key_env": self.api_key_env,
            "api_key_present": bool(api_key),
            "status": "READY" if bool(api_key) else "MISSING_KEY",
        }

    @staticmethod
    def encode_image_to_base64(image: Image.Image, format: str = "PNG") -> str:
        """Converts PIL Image to base64 string."""
        buffered = io.BytesIO()
        if image.mode != "RGB":
            image = image.convert("RGB")
        image.save(buffered, format=format)
        return base64.b64encode(buffered.getvalue()).decode("utf-8")

    @staticmethod
    def encode_image_to_bytes(image: Image.Image, format: str = "PNG") -> bytes:
        """Converts PIL Image to raw bytes."""
        buffered = io.BytesIO()
        if image.mode != "RGB":
            image = image.convert("RGB")
        image.save(buffered, format=format)
        return buffered.getvalue()

    @abc.abstractmethod
    def send_request(
        self,
        image: Optional[Image.Image],
        prompt: str,
    ) -> Dict[str, Any]:
        """Sends request to provider API and returns normalized response dictionary.
        
        Return format:
        {
            "content": str,
            "prompt_tokens": int | None,
            "completion_tokens": int | None,
            "total_tokens": int | None,
            "latency_ms": float,
            "provider": str,
            "model": str,
            "request_id": str | None,
            "raw_response": dict | None,
        }
        """
        raise NotImplementedError
