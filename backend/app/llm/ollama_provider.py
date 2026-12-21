"""LLMProvider backed by a local Ollama server (free, offline, no API key)."""

import json
from collections.abc import Iterator

import httpx

from app.llm.base import LLMError

# Ollama's chat endpoint streams newline-delimited JSON: one JSON object per line, the last
# one carrying "done": true. See https://github.com/ollama/ollama/blob/main/docs/api.md
_CHAT_PATH = "/api/chat"


class OllamaProvider:
    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        max_tokens: int,
        timeout: float = 120.0,
        client: httpx.Client | None = None,
    ) -> None:
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._max_tokens = max_tokens
        # A local model can be slow, so the default timeout is generous. `client` lets tests
        # inject a fake transport instead of a running server.
        self._client = client or httpx.Client(timeout=timeout)

    @property
    def model_name(self) -> str:
        return self._model

    def stream(self, system: str, user: str) -> Iterator[str]:
        payload = {
            "model": self._model,
            "stream": True,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "options": {"num_predict": self._max_tokens},
        }
        try:
            with self._client.stream("POST", self._base_url + _CHAT_PATH, json=payload) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line:
                        continue
                    event = json.loads(line)
                    if error := event.get("error"):
                        raise LLMError(f"Ollama error: {error}")
                    if piece := event.get("message", {}).get("content"):
                        yield piece
                    if event.get("done"):
                        break
        except httpx.HTTPStatusError as exc:
            detail = (
                f"Ollama returned HTTP {exc.response.status_code}. "
                f"Is the model '{self._model}' pulled? Try: ollama pull {self._model}"
            )
            raise LLMError(detail) from exc
        except httpx.RequestError as exc:
            raise LLMError(
                f"Could not reach Ollama at {self._base_url}. Is it running? Try: ollama serve"
            ) from exc
