"""Configurable client for a JSON chat-completion API."""

from __future__ import annotations

import json
from typing import Any
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


class ChatAPIClient:
    """Use an explicitly configured API base URL and optional bearer token.

    The service must accept ``model``, ``messages`` and generation options at
    ``/chat/completions`` and return a JSON object with ``choices``. For a
    different protocol, replace this adapter while keeping callers unchanged.
    """

    def __init__(
        self, *, base_url: str, api_key: str = "", timeout: float = 60.0
    ) -> None:
        base_url = base_url.strip().rstrip("/")
        parsed = urlsplit(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("Configure an HTTP(S) API base URL before use.")
        self.endpoint = (
            base_url if base_url.endswith("/chat/completions")
            else f"{base_url}/chat/completions"
        )
        self._api_key = api_key
        self.timeout = float(timeout)

    def create(
        self, *, model: str, messages: list[dict[str, Any]], **options: Any
    ) -> dict[str, Any]:
        """Send a non-streaming request; no provider or model is selected here."""
        model = model.strip()
        if not model:
            raise ValueError("Configure a model identifier before use.")
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        payload = {"model": model, "messages": messages, **options}
        request = Request(
            self.endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urlopen(request, timeout=self.timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
        if not isinstance(result, dict):
            raise ValueError("The chat API must return a JSON object.")
        return result
