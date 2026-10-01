"""Provider adapters factory for Frontier API models."""

from typing import Any, Dict
from src.models.providers.base import BaseProviderAdapter
from src.models.providers.gemini_adapter import GeminiAdapter
from src.models.providers.openai_adapter import OpenAIAdapter
from src.models.providers.openai_compatible_adapter import OpenAICompatibleAdapter


def create_adapter(config: Dict[str, Any]) -> BaseProviderAdapter:
    """Factory creating provider adapter from configuration dictionary."""
    provider = str(config.get("provider", "")).lower()

    if provider in ["gemini", "google"]:
        return GeminiAdapter(config)
    elif provider in ["openai"]:
        return OpenAIAdapter(config)
    elif provider in ["openrouter", "openai_compatible", "generic_openai"]:
        return OpenAICompatibleAdapter(config)
    else:
        raise ValueError(
            f"Unsupported provider '{provider}'. Supported: ['gemini', 'openai', 'openrouter', 'openai_compatible']."
        )


__all__ = [
    "BaseProviderAdapter",
    "GeminiAdapter",
    "OpenAIAdapter",
    "OpenAICompatibleAdapter",
    "create_adapter",
]
