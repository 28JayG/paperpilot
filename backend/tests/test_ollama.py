import json
from collections.abc import Callable

import httpx
import pytest

from app.config import Settings
from app.llm import build_llm_provider
from app.llm.base import LLMError
from app.llm.ollama_provider import OllamaProvider

NDJSON = (
    '{"message":{"role":"assistant","content":"Hel"},"done":false}\n'
    '{"message":{"role":"assistant","content":"lo"},"done":false}\n'
    '{"message":{"role":"assistant","content":""},"done":false}\n'
    '{"message":{"role":"assistant","content":" world"},"done":true}\n'
    '{"message":{"role":"assistant","content":"ignored after done"},"done":false}\n'
)


def provider(handler: Callable[[httpx.Request], httpx.Response]) -> OllamaProvider:
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return OllamaProvider(
        model="llama3.2", base_url="http://localhost:11434", max_tokens=256, client=client
    )


def test_streams_content_pieces_and_stops_at_done() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=NDJSON)

    assert list(provider(handler).stream("rules", "question")) == ["Hel", "lo", " world"]


def test_request_carries_model_messages_and_token_limit() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        assert request.url.path == "/api/chat"
        return httpx.Response(200, content=NDJSON)

    list(provider(handler).stream("the rules", "the question"))
    assert captured["model"] == "llama3.2"
    assert captured["stream"] is True
    assert captured["messages"] == [
        {"role": "system", "content": "the rules"},
        {"role": "user", "content": "the question"},
    ]
    assert captured["options"] == {"num_predict": 256}


def test_connection_failure_explains_how_to_start_ollama() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(LLMError, match="ollama serve"):
        list(provider(handler).stream("s", "u"))


def test_http_error_suggests_pulling_the_model() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(404, content='{"error":"model not found"}')

    with pytest.raises(LLMError, match=r"ollama pull llama3\.2"):
        list(provider(handler).stream("s", "u"))


def test_error_line_mid_stream_is_raised() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        body = (
            '{"message":{"role":"assistant","content":"partial"},"done":false}\n'
            '{"error":"out of memory"}\n'
        )
        return httpx.Response(200, content=body)

    gen = provider(handler).stream("s", "u")
    assert next(gen) == "partial"
    with pytest.raises(LLMError, match="out of memory"):
        next(gen)


def test_model_name_is_exposed() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=NDJSON)

    assert provider(handler).model_name == "llama3.2"


def test_factory_builds_ollama_by_default() -> None:
    built = build_llm_provider(Settings(ollama_model="llama3.2"))
    assert isinstance(built, OllamaProvider)
    assert built.model_name == "llama3.2"


def test_factory_builds_anthropic_when_selected() -> None:
    from app.llm.anthropic_provider import AnthropicProvider

    built = build_llm_provider(Settings(llm_provider="anthropic", anthropic_api_key="sk-test"))
    assert isinstance(built, AnthropicProvider)
    assert built.model_name == "claude-opus-5-5"
