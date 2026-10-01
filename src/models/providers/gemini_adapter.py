"""
Google Gemini provider adapter supporting official SDKs and zero-dependency REST fallback.

Designed for:
- VMMU benchmark
- Clean Input Contract
- Gemini 3.x thinking models
- Structured response extraction
- Usage metadata
- Latency tracking
- Retry with exponential backoff
"""

import datetime
import json
import random
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Optional

from PIL import Image

from src.models.providers.base import BaseProviderAdapter


class GeminiAdapter(BaseProviderAdapter):
    """
    Adapter for Google Gemini models on VMMU benchmark.

    Supported backends:
    1. Official `google-genai` SDK
    2. Legacy `google-generativeai` SDK
    3. Direct REST API fallback

    Core guarantees:
    - Strict clean input contract
    - Image + Vietnamese prompt only
    - No external tools for baseline
    - Optional thinking configuration
    - Thought content separated from final answer
    - Full raw response retained for debugging
    - Token usage captured when available
    - Latency captured
    - Retry on transient failures
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

        self._sdk_client = None
        self._sdk_type = None

        self._init_backend()

    # ------------------------------------------------------------------
    # Backend initialization
    # ------------------------------------------------------------------

    def _init_backend(self):
        """
        Initialize the best available Gemini backend.

        Priority:
        1. google-genai
        2. google-generativeai
        3. REST
        """
        api_key = self.get_api_key()

        if not api_key:
            self._sdk_type = "rest"
            return

        # --------------------------------------------------------------
        # 1. Modern google-genai SDK
        # --------------------------------------------------------------
        try:
            from google import genai
            from google.genai import types

            client_kwargs = {"api_key": api_key}
            if hasattr(self, "timeout_s") and self.timeout_s:
                client_kwargs["http_options"] = types.HttpOptions(
                    timeout=self.timeout_s * 1000
                )

            self._sdk_client = genai.Client(**client_kwargs)
            self._sdk_type = "google-genai"
            return

        except ImportError:
            pass

        # --------------------------------------------------------------
        # 2. Legacy google-generativeai SDK
        # --------------------------------------------------------------
        try:
            import google.generativeai as legacy_genai

            legacy_genai.configure(api_key=api_key)

            self._sdk_client = legacy_genai.GenerativeModel(
                self.model_id
            )

            self._sdk_type = "google-generativeai"
            return

        except ImportError:
            pass

        # --------------------------------------------------------------
        # 3. REST fallback
        # --------------------------------------------------------------
        self._sdk_type = "rest"

    # ------------------------------------------------------------------
    # Main request entry
    # ------------------------------------------------------------------

    def send_request(
        self,
        image: Optional[Image.Image],
        prompt: str,
    ) -> Dict[str, Any]:
        """
        Execute one Gemini inference request.

        Returns normalized result:
        {
            "content": str,
            "prompt_tokens": int | None,
            "completion_tokens": int | None,
            "total_tokens": int | None,
            "latency_ms": float,
            "provider": str,
            "model": str,
            "request_id": str | None,
            "raw_response": dict,
        }
        """

        api_key = self.get_api_key()

        if not api_key:
            raise ValueError(
                f"Missing API key for Gemini. "
                f"Set environment variable '{self.api_key_env}'."
            )

        if self._sdk_client is None and self._sdk_type != "rest":
            self._init_backend()

        last_error = None

        for attempt in range(self.max_retries + 1):
            start_time = time.perf_counter()
            print(f"---")
            print(f"[GeminiAdapter] SDK: {self._sdk_type} | Attempt: {attempt + 1}/{self.max_retries + 1}")
            print(f"[GeminiAdapter] Request start: {datetime.datetime.now().isoformat()}")

            try:
                if self._sdk_type == "google-genai":
                    result = self._call_google_genai(
                        image=image,
                        prompt=prompt,
                    )

                elif self._sdk_type == "google-generativeai":
                    result = self._call_legacy_genai(
                        image=image,
                        prompt=prompt,
                    )

                else:
                    result = self._call_rest(
                        image=image,
                        prompt=prompt,
                        api_key=api_key,
                    )

                latency_ms = (
                    time.perf_counter() - start_time
                ) * 1000.0

                result["latency_ms"] = round(latency_ms, 2)

                print(f"[GeminiAdapter] Response received! Latency: {latency_ms:.0f} ms")
                
                finish_reason = None
                raw_resp = result.get("raw_response", {})
                if isinstance(raw_resp, dict):
                    cands = raw_resp.get("candidates", [])
                    if cands and isinstance(cands, list) and isinstance(cands[0], dict):
                        finish_reason = cands[0].get("finishReason") or cands[0].get("finish_reason")
                
                print(f"[GeminiAdapter] Finish reason: {finish_reason}")
                
                t_sum = result.get("thought_summary")
                t_len = len(t_sum) if t_sum else 0
                c_len = len(result.get("content") or "")
                
                print(f"[GeminiAdapter] Prompt tokens: {result.get('prompt_tokens')}")
                print(f"[GeminiAdapter] Candidate tokens: {result.get('completion_tokens')}")
                print(f"[GeminiAdapter] Total tokens: {result.get('total_tokens')}")
                print(f"[GeminiAdapter] Thought text length (chars): {t_len}")
                print(f"[GeminiAdapter] Final text length (chars): {c_len}")
                print(f"---")

                return result

            except Exception as exc:
                last_error = exc

                error_message = str(exc).lower()

                is_retryable = any(
                    token in error_message
                    for token in [
                        "429",
                        "resource_exhausted",
                        "quota",
                        "timeout",
                        "500",
                        "502",
                        "503",
                        "504",
                        "deadline",
                        "temporarily unavailable",
                    ]
                )

                if (
                    attempt < self.max_retries
                    and is_retryable
                ):
                    delay = (
                        self.base_delay_s * (2 ** attempt)
                    ) + random.uniform(0.1, 1.0)

                    time.sleep(delay)
                    continue

                break

        raise RuntimeError(
            f"Gemini request failed after "
            f"{self.max_retries + 1} attempts "
            f"for model '{self.model_id}': {last_error}"
        )

    # ------------------------------------------------------------------
    # Gemini 3.x helper: generation config
    # ------------------------------------------------------------------

    def _build_google_genai_config(self, types):
        """
        Build GenerateContentConfig for modern google-genai SDK.

        Notes:
        - Gemini 3.x uses thinking_level for thinking models.
        - Baseline tools/search are intentionally disabled.
        - For Gemini 3.8 Flash, temperature is omitted.
        """

        config_args: Dict[str, Any] = {
            "max_output_tokens": self.max_output_tokens,
            "tools": None,
        }

        reasoning_cfg = self.config.get(
            "reasoning",
            {},
        )

        reasoning_enabled = reasoning_cfg.get(
            "enabled",
            False,
        )

        # --------------------------------------------------------------
        # Thinking configuration
        # --------------------------------------------------------------

        if reasoning_enabled:
            thinking_level = reasoning_cfg.get(
                "thinking_level"
            )

            thinking_budget = reasoning_cfg.get(
                "thinking_budget"
            )

            try:
                # Gemini 3.x preferred configuration
                if thinking_level:
                    thinking_kwargs = {
                        "thinking_level": thinking_level
                    }

                    # Do not expose thought summaries to the evaluator
                    try:
                        thinking_kwargs[
                            "include_thoughts"
                        ] = False
                    except Exception:
                        pass

                    try:
                        config_args[
                            "thinking_config"
                        ] = types.ThinkingConfig(
                            **thinking_kwargs
                        )
                    except TypeError:
                        # Older SDK may not understand
                        # include_thoughts
                        config_args[
                            "thinking_config"
                        ] = types.ThinkingConfig(
                            thinking_level=thinking_level
                        )

                elif thinking_budget is not None:
                    config_args[
                        "thinking_config"
                    ] = types.ThinkingConfig(
                        thinking_budget=thinking_budget
                    )

            except Exception:
                # Keep request alive if SDK version has
                # slightly different ThinkingConfig schema.
                pass

        else:
            # Explicitly disable thinking when requested.
            try:
                config_args[
                    "thinking_config"
                ] = types.ThinkingConfig(
                    thinking_budget=0
                )
            except Exception:
                pass

        # --------------------------------------------------------------
        # Temperature
        # --------------------------------------------------------------
        #
        # Gemini 3.8 Flash should not be forced to use
        # temperature/top_p-style legacy decoding parameters.
        #
        # For other Gemini models, keep temperature only if the
        # configuration explicitly enables it.
        #
        is_gemini_38_flash = (
            "gemini-3.8-flash"
            in self.model_id.lower()
        )

        if not is_gemini_38_flash:
            if self.temperature is not None:
                config_args["temperature"] = self.temperature

        return types.GenerateContentConfig(
            **config_args
        )

    # ------------------------------------------------------------------
    # Modern google-genai
    # ------------------------------------------------------------------

    def _call_google_genai(
        self,
        image: Optional[Image.Image],
        prompt: str,
    ) -> Dict[str, Any]:
        """
        Call the modern `google-genai` SDK.
        """

        from google.genai import types

        contents = []

        # --------------------------------------------------------------
        # Image
        # --------------------------------------------------------------

        if image is not None:
            image_bytes = self.encode_image_to_bytes(
                image,
                format="PNG",
            )

            contents.append(
                types.Part.from_bytes(
                    data=image_bytes,
                    mime_type="image/png",
                )
            )

        # --------------------------------------------------------------
        # Prompt
        # --------------------------------------------------------------

        contents.append(prompt)

        # --------------------------------------------------------------
        # Generation config
        # --------------------------------------------------------------

        generation_config = (
            self._build_google_genai_config(
                types
            )
        )

        # --------------------------------------------------------------
        # API call
        # --------------------------------------------------------------

        response = (
            self._sdk_client.models.generate_content(
                model=self.model_id,
                contents=contents,
                config=generation_config,
            )
        )

        # --------------------------------------------------------------
        # Extract content + thought separately
        # --------------------------------------------------------------

        final_text_parts = []
        thought_text_parts = []

        try:
            candidates = response.candidates or []

            if candidates:
                candidate = candidates[0]

                candidate_content = getattr(
                    candidate,
                    "content",
                    None,
                )

                parts = (
                    getattr(
                        candidate_content,
                        "parts",
                        [],
                    )
                    or []
                )

                for part in parts:
                    text = getattr(
                        part,
                        "text",
                        None,
                    )

                    if not text:
                        continue

                    is_thought = bool(
                        getattr(
                            part,
                            "thought",
                            False,
                        )
                    )

                    if is_thought:
                        thought_text_parts.append(
                            text
                        )
                    else:
                        final_text_parts.append(
                            text
                        )

        except Exception:
            pass

        # --------------------------------------------------------------
        # Fallback response.text
        # --------------------------------------------------------------

        content = "".join(
            final_text_parts
        ).strip()

        if not content:
            try:
                fallback_text = getattr(
                    response,
                    "text",
                    None,
                )

                if fallback_text:
                    content = fallback_text.strip()

            except Exception:
                pass

        # --------------------------------------------------------------
        # Usage metadata
        # --------------------------------------------------------------

        prompt_tokens = None
        completion_tokens = None
        total_tokens = None

        usage_metadata = getattr(
            response,
            "usage_metadata",
            None,
        )

        if usage_metadata is not None:
            prompt_tokens = getattr(
                usage_metadata,
                "prompt_token_count",
                None,
            )

            completion_tokens = getattr(
                usage_metadata,
                "candidates_token_count",
                None,
            )

            total_tokens = getattr(
                usage_metadata,
                "total_token_count",
                None,
            )

        # --------------------------------------------------------------
        # Raw response preservation
        # --------------------------------------------------------------

        raw_response: Dict[str, Any]

        try:
            if hasattr(response, "to_json_dict"):
                raw_response = (
                    response.to_json_dict()
                )

            elif hasattr(response, "model_dump"):
                raw_response = (
                    response.model_dump(
                        mode="json"
                    )
                )

            elif hasattr(response, "to_dict"):
                raw_response = response.to_dict()

            else:
                raw_response = {
                    "text": content,
                    "thought_summary": (
                        "".join(
                            thought_text_parts
                        )
                        if thought_text_parts
                        else None
                    ),
                }

        except Exception:
            raw_response = {
                "text": content,
                "thought_summary": (
                    "".join(
                        thought_text_parts
                    )
                    if thought_text_parts
                    else None
                ),
            }

        # --------------------------------------------------------------
        # Request ID
        # --------------------------------------------------------------

        request_id = getattr(
            response,
            "response_id",
            None,
        )

        return {
            "content": content,
            "thought_summary": (
                "".join(
                    thought_text_parts
                ).strip()
                if thought_text_parts
                else None
            ),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "provider": self.provider_name,
            "model": self.model_id,
            "request_id": request_id,
            "raw_response": raw_response,
        }

    # ------------------------------------------------------------------
    # Legacy google-generativeai
    # ------------------------------------------------------------------

    def _call_legacy_genai(
        self,
        image: Optional[Image.Image],
        prompt: str,
    ) -> Dict[str, Any]:
        """
        Call the legacy `google-generativeai` SDK.
        """

        import google.generativeai as legacy_genai

        contents = []

        if image is not None:
            contents.append(image)

        contents.append(prompt)

        generation_config = (
            legacy_genai.GenerationConfig(
                temperature=self.temperature,
                max_output_tokens=(
                    self.max_output_tokens
                ),
            )
        )

        response = (
            self._sdk_client.generate_content(
                contents=contents,
                generation_config=generation_config,
            )
        )

        final_text_parts = []
        thought_text_parts = []

        try:
            candidates = response.candidates or []

            if candidates:
                candidate = candidates[0]

                candidate_content = getattr(
                    candidate,
                    "content",
                    None,
                )

                parts = (
                    getattr(
                        candidate_content,
                        "parts",
                        [],
                    )
                    or []
                )

                for part in parts:
                    text = getattr(
                        part,
                        "text",
                        None,
                    )

                    if not text:
                        continue

                    is_thought = bool(
                        getattr(
                            part,
                            "thought",
                            False,
                        )
                    )

                    if is_thought:
                        thought_text_parts.append(
                            text
                        )
                    else:
                        final_text_parts.append(
                            text
                        )

        except Exception:
            pass

        content = "".join(
            final_text_parts
        ).strip()

        # Fallback
        if not content:
            try:
                fallback_text = getattr(
                    response,
                    "text",
                    None,
                )

                if fallback_text:
                    content = fallback_text.strip()

            except Exception:
                pass

        # Usage
        prompt_tokens = None
        completion_tokens = None
        total_tokens = None

        usage_metadata = getattr(
            response,
            "usage_metadata",
            None,
        )

        if usage_metadata is not None:
            prompt_tokens = getattr(
                usage_metadata,
                "prompt_token_count",
                None,
            )

            completion_tokens = getattr(
                usage_metadata,
                "candidates_token_count",
                None,
            )

            total_tokens = getattr(
                usage_metadata,
                "total_token_count",
                None,
            )

        # Raw response
        raw_response: Dict[str, Any]

        try:
            if hasattr(response, "to_dict"):
                raw_response = response.to_dict()
            else:
                raw_response = {
                    "text": content,
                    "thought_summary": (
                        "".join(
                            thought_text_parts
                        )
                        if thought_text_parts
                        else None
                    ),
                }

        except Exception:
            raw_response = {
                "text": content,
                "thought_summary": (
                    "".join(
                        thought_text_parts
                    )
                    if thought_text_parts
                    else None
                ),
            }

        return {
            "content": content,
            "thought_summary": (
                "".join(
                    thought_text_parts
                ).strip()
                if thought_text_parts
                else None
            ),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "provider": self.provider_name,
            "model": self.model_id,
            "request_id": None,
            "raw_response": raw_response,
        }

    # ------------------------------------------------------------------
    # REST API
    # ------------------------------------------------------------------

    def _call_rest(
        self,
        image: Optional[Image.Image],
        prompt: str,
        api_key: str,
    ) -> Dict[str, Any]:
        """
        Call Gemini REST API directly.

        This is used only when google-genai and legacy SDKs
        are not installed.
        """

        url = (
            "https://generativelanguage.googleapis.com/"
            f"v1beta/models/{self.model_id}:generateContent"
            f"?key={api_key}"
        )

        parts = []

        # --------------------------------------------------------------
        # Image
        # --------------------------------------------------------------

        if image is not None:
            base64_data = (
                self.encode_image_to_base64(
                    image,
                    format="PNG",
                )
            )

            parts.append(
                {
                    "inline_data": {
                        "mime_type": "image/png",
                        "data": base64_data,
                    }
                }
            )

        # --------------------------------------------------------------
        # Prompt
        # --------------------------------------------------------------

        parts.append(
            {
                "text": prompt
            }
        )

        # --------------------------------------------------------------
        # Generation config
        # --------------------------------------------------------------

        generation_config = {
            "maxOutputTokens": (
                self.max_output_tokens
            )
        }

        # Gemini 3.8 Flash:
        # do not send legacy temperature.
        is_gemini_38_flash = (
            "gemini-3.8-flash"
            in self.model_id.lower()
        )

        if not is_gemini_38_flash:
            if self.temperature is not None:
                generation_config[
                    "temperature"
                ] = self.temperature

        # --------------------------------------------------------------
        # Thinking
        # --------------------------------------------------------------

        reasoning_cfg = self.config.get(
            "reasoning",
            {},
        )

        reasoning_enabled = reasoning_cfg.get(
            "enabled",
            False,
        )

        if reasoning_enabled:

            thinking_level = reasoning_cfg.get(
                "thinking_level"
            )

            thinking_budget = reasoning_cfg.get(
                "thinking_budget"
            )

            if thinking_level:
                generation_config[
                    "thinkingConfig"
                ] = {
                    "thinkingLevel": (
                        thinking_level
                    ),
                    "includeThoughts": False,
                }

            elif thinking_budget is not None:
                generation_config[
                    "thinkingConfig"
                ] = {
                    "thinkingBudget": (
                        thinking_budget
                    ),
                    "includeThoughts": False,
                }

        else:
            generation_config[
                "thinkingConfig"
            ] = {
                "thinkingBudget": 0
            }

        # --------------------------------------------------------------
        # Request payload
        # --------------------------------------------------------------

        payload = {
            "contents": [
                {
                    "parts": parts
                }
            ],
            "generationConfig": generation_config,

            # Baseline:
            # no search, no tools.
        }

        data_bytes = json.dumps(
            payload
        ).encode("utf-8")

        request = urllib.request.Request(
            url,
            data=data_bytes,
            headers={
                "Content-Type": (
                    "application/json"
                )
            },
            method="POST",
        )

        # --------------------------------------------------------------
        # HTTP request
        # --------------------------------------------------------------

        with urllib.request.urlopen(
            request,
            timeout=self.timeout_s,
        ) as response:

            response_bytes = (
                response.read()
            )

            response_json = json.loads(
                response_bytes.decode(
                    "utf-8"
                )
            )

        # --------------------------------------------------------------
        # Parse response parts
        # --------------------------------------------------------------

        final_text_parts = []
        thought_text_parts = []

        try:
            candidates = response_json.get(
                "candidates",
                [],
            )

            if candidates:

                candidate = candidates[0]

                candidate_content = (
                    candidate.get(
                        "content",
                        {}
                    )
                )

                content_parts = (
                    candidate_content.get(
                        "parts",
                        []
                    )
                    or []
                )

                for part in content_parts:

                    text = part.get(
                        "text",
                        ""
                    )

                    if not text:
                        continue

                    is_thought = bool(
                        part.get(
                            "thought",
                            False
                        )
                    )

                    if is_thought:
                        thought_text_parts.append(
                            text
                        )
                    else:
                        final_text_parts.append(
                            text
                        )

        except Exception:
            pass

        content = "".join(
            final_text_parts
        ).strip()

        # --------------------------------------------------------------
        # Usage metadata
        # --------------------------------------------------------------

        usage = response_json.get(
            "usageMetadata",
            {},
        )

        prompt_tokens = usage.get(
            "promptTokenCount"
        )

        completion_tokens = usage.get(
            "candidatesTokenCount"
        )

        total_tokens = usage.get(
            "totalTokenCount"
        )

        # --------------------------------------------------------------
        # Candidate metadata
        # --------------------------------------------------------------

        request_id = response_json.get(
            "responseId"
        )

        return {
            "content": content,
            "thought_summary": (
                "".join(
                    thought_text_parts
                ).strip()
                if thought_text_parts
                else None
            ),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "provider": self.provider_name,
            "model": self.model_id,
            "request_id": request_id,
            "raw_response": response_json,
        }