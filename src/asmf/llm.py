"""Small dependency-free client for OpenAI-compatible chat completions."""

from __future__ import annotations

import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from typing import Any


class LLMError(RuntimeError):
    """Raised when the configured chat-completions service cannot answer."""


class OpenAICompatibleClient:
    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str,
        timeout: int = 45,
        reasoning_effort: str = "low",
    ):
        if not api_key:
            raise ValueError("API key is required")
        if not model:
            raise ValueError("Model name is required")
        if not base_url.startswith(("https://", "http://")):
            raise ValueError("base_url must start with http:// or https://")
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.reasoning_effort = reasoning_effort

    @classmethod
    def from_environment(cls) -> "OpenAICompatibleClient":
        return cls(
            api_key=os.environ.get("ASMF_API_KEY") or os.environ.get("OPENAI_API_KEY", ""),
            model=os.environ.get("ASMF_MODEL", "gpt-6-luna"),
            base_url=(
                os.environ.get("ASMF_API_BASE")
                or os.environ.get("OPENAI_API_BASE")
                or "https://api.openai.com/v1"
            ),
            reasoning_effort=os.environ.get("ASMF_REASONING_EFFORT", "low"),
        )

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.5,
        max_tokens: int = 600,
    ) -> str:
        payload: dict[str, Any] = {"model": self.model, "messages": messages}
        model_lower = self.model.casefold()
        is_gpt_reasoning = model_lower.startswith(("gpt-5", "gpt-6"))
        if is_gpt_reasoning:
            # GPT reasoning models use max_completion_tokens and reasoning.effort.
            # Temperature is omitted for broad compatibility with newer GPT variants.
            payload["max_completion_tokens"] = max_tokens
            payload["reasoning"] = {"effort": self.reasoning_effort}
        else:
            payload["max_tokens"] = max_tokens
            payload["temperature"] = temperature

        request = Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                result = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:800]
            raise LLMError(f"Chat API returned HTTP {exc.code}: {detail}") from exc
        except (URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise LLMError(f"Could not complete chat request: {exc}") from exc

        if result.get("error"):
            raise LLMError(f"Chat API error: {str(result['error'])[:800]}")
        try:
            choice = result["choices"][0]
            message = choice["message"]
            content = message.get("content")
            finish_reason = choice.get("finish_reason")
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("Chat API response did not contain a message") from exc

        if isinstance(content, list):
            content = "".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
        if not isinstance(content, str) or not content.strip():
            if finish_reason == "length":
                raise LLMError(
                    "Model reached the completion-token limit before returning visible text; "
                    "increase ASMF output budget or reduce reasoning effort."
                )
            raise LLMError(
                f"Chat API returned no visible text (finish_reason={finish_reason!r})"
            )
        return content.strip()
