"""Provider-agnostic Frontier API Runner for VMMU multimodal benchmark."""

import os
from pathlib import Path
from typing import Any, Dict, Optional, Union
import yaml

from src.models.providers import BaseProviderAdapter, create_adapter


class FrontierAPIRunner:
    """Unified runner interfacing frontier commercial APIs with VMMU benchmark infrastructure.
    
    Guarantees:
    - Provider-agnostic: Evaluator never receives provider-specific JSON schemas.
    - Zero Leakage: Only passes prompt and image to provider adapter.
    - No Silent Mocking: is_mock is always False for real API inference.
    """

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        model_key: Optional[str] = None,
        config_path: Union[str, Path] = "configs/frontier_models.yaml",
    ):
        if config is None:
            if not model_key:
                raise ValueError("Must provide either 'config' dict or 'model_key' from registry.")
            config = self.load_model_config(model_key, config_path=config_path)

        self.config = config
        self.model_key = model_key or config.get("model_key", "custom_frontier")
        self.provider = config.get("provider", "unknown")
        self.model_name = config.get("model_id", "unknown_model")
        self.backend_model_id = self.model_name
        self.mode = "api"
        self.is_mock = False

        self.adapter: BaseProviderAdapter = create_adapter(self.config)

    @classmethod
    def load_model_config(
        cls,
        model_key: str,
        config_path: Union[str, Path] = "configs/frontier_models.yaml",
    ) -> Dict[str, Any]:
        """Loads a model configuration block from YAML registry."""
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Model registry not found at '{path.resolve()}'.")

        with open(path, "r", encoding="utf-8") as f:
            registry = yaml.safe_load(f) or {}

        model_key = model_key.strip()
        models = registry.get("models", {})
        if model_key in models:
            cfg = dict(models[model_key])
            cfg["model_key"] = model_key
            return cfg

        # Check if model_key matches any model_id directly
        for k, m in models.items():
            if m.get("model_id") == model_key:
                cfg = dict(m)
                cfg["model_key"] = k
                return cfg

        # Intelligent dynamic auto-configuration for unlisted model IDs
        key_lower = model_key.lower()
        if "gemini" in key_lower:
            print(f"[INFO] Auto-configuring unlisted model '{model_key}' with Gemini provider.")
            return {
                "model_key": model_key,
                "provider": "gemini",
                "model_id": model_key,
                "api_key_env": "GEMINI_API_KEY",
                "temperature": 0.0,
                "max_output_tokens": 1024,
                "timeout_s": 180,
                "pricing": {"input_usd_per_1m": 0.15, "output_usd_per_1m": 0.60},
            }
        elif any(p in key_lower for p in ["gpt", "o1", "o3", "o4"]):
            print(f"[INFO] Auto-configuring unlisted model '{model_key}' with OpenAI provider.")
            return {
                "model_key": model_key,
                "provider": "openai",
                "model_id": model_key,
                "api_key_env": "OPENAI_API_KEY",
                "temperature": 0.0,
                "max_output_tokens": 1024,
                "timeout_s": 180,
                "pricing": {"input_usd_per_1m": 2.50, "output_usd_per_1m": 10.00},
            }

        available = list(models.keys()) + [m.get("model_id") for m in models.values() if m.get("model_id")]
        raise KeyError(
            f"Model key or ID '{model_key}' not found in registry '{path}'. Available keys: {available}"
        )

    @classmethod
    def from_model_key(
        cls,
        model_key: str,
        config_path: Union[str, Path] = "configs/frontier_models.yaml",
    ) -> "FrontierAPIRunner":
        """Convenience constructor to instantiate runner from registry key."""
        config = cls.load_model_config(model_key, config_path=config_path)
        return cls(config=config, model_key=model_key, config_path=config_path)

    def validate_environment(self) -> Dict[str, Any]:
        """Validates if credentials and adapter are ready."""
        info = self.adapter.validate_environment()
        info["model_key"] = self.model_key
        return info

    def generate(self, model_input: Dict[str, Any]) -> Dict[str, Any]:
        """Executes inference on model input complying with Clean Input Contract.
        
        Args:
            model_input: Dict containing 'prompt' (str) and optionally 'image' (PIL.Image).
            
        Returns:
            Normalized record containing:
            - content: str
            - prompt_tokens: int | None
            - completion_tokens: int | None
            - total_tokens: int | None
            - latency_ms: float
            - provider: str
            - model: str
            - request_id: str | None
            - raw_response: dict | None
        """
        image = model_input.get("image")
        prompt = model_input.get("prompt", "")

        return self.adapter.send_request(image=image, prompt=prompt)
