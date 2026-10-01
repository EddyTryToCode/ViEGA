"""Generic OpenAI-compatible and OpenRouter provider adapter."""

from typing import Any, Dict, Optional
from src.models.providers.openai_adapter import OpenAIAdapter


class OpenAICompatibleAdapter(OpenAIAdapter):
    """Adapter for OpenRouter and OpenAI-compatible inference gateways.
    
    Inherits complete multimodal, retry, and token accounting infrastructure from OpenAIAdapter.
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        # Default OpenRouter endpoint if not provided
        if "base_url" in config:
            self.base_url = config["base_url"].rstrip("/")
        elif config.get("provider") == "openrouter":
            self.base_url = "https://openrouter.ai/api/v1"
        else:
            self.base_url = config.get("base_url", "https://api.openai.com/v1").rstrip("/")
