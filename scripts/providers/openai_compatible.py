"""OpenAI-compatible Chat Completions provider using requests."""

from __future__ import annotations

import os
from typing import Any

class OpenAICompatibleProvider:
    """Call a configurable provider without logging or persisting credentials."""

    def __init__(
        self,
        *,
        model_name: str,
        base_url: str,
        api_key_env: str,
        timeout_seconds: float = 120.0,
    ) -> None:
        if not base_url.startswith(("https://", "http://")):
            raise ValueError("provider base URL must start with http:// or https://")
        api_key = os.environ.get(api_key_env)
        if not api_key:
            raise ValueError(f"required API key environment variable is not set: {api_key_env}")
        self.model_name = model_name
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._api_key = api_key
        self._timeout_seconds = timeout_seconds

    def generate(self, *, system_prompt: str, user_prompt: str, seed: int | None) -> str:
        try:
            import requests
        except ImportError as exc:
            raise RuntimeError("openai-compatible generation requires the requests package") from exc
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.8,
            "response_format": {"type": "json_object"},
        }
        if seed is not None:
            payload["seed"] = seed
        response = requests.post(
            self._url,
            headers={"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"},
            json=payload,
            timeout=self._timeout_seconds,
        )
        if response.status_code == 429 or response.status_code >= 500:
            raise RuntimeError(f"retryable provider HTTP {response.status_code}")
        response.raise_for_status()
        data = response.json()
        try:
            return str(data["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("provider returned an unexpected Chat Completions schema") from exc
