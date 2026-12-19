from collections.abc import Iterator, Sequence
from types import SimpleNamespace
from typing import Any, cast

import anthropic
import pytest

from app.llm.anthropic_provider import FALLBACK_BETA, AnthropicProvider
from app.llm.base import LLMError, LLMRefusal


class FakeStream:
    def __init__(self, pieces: Sequence[str], stop_reason: str) -> None:
        self._pieces = pieces
        self._stop_reason = stop_reason

    def __enter__(self) -> "FakeStream":
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    @property
    def text_stream(self) -> Iterator[str]:
        return iter(self._pieces)

    def get_final_message(self) -> SimpleNamespace:
        return SimpleNamespace(stop_reason=self._stop_reason)


class FakeMessages:
    def __init__(
        self,
        pieces: Sequence[str] = ("a", "b"),
        stop_reason: str = "end_turn",
        fail: Exception | None = None,
    ) -> None:
        self.requests: list[dict[str, Any]] = []
        self._pieces = pieces
        self._stop_reason = stop_reason
        self._fail = fail

    def stream(self, **request: Any) -> FakeStream:
        self.requests.append(request)
        if self._fail is not None:
            raise self._fail
        return FakeStream(self._pieces, self._stop_reason)


def provider(messages: FakeMessages, *, refusal_fallback: bool = True) -> AnthropicProvider:
    client = cast(anthropic.Anthropic, SimpleNamespace(beta=SimpleNamespace(messages=messages)))
    return AnthropicProvider(
        model="test-model", max_tokens=123, refusal_fallback=refusal_fallback, client=client
    )


def test_text_is_passed_through_in_order() -> None:
    messages = FakeMessages(pieces=["Hel", "lo ", "there"])
    assert list(provider(messages).stream("rules", "question")) == ["Hel", "lo ", "there"]


def test_request_carries_model_limit_system_and_user_message() -> None:
    messages = FakeMessages()
    list(provider(messages).stream("the rules", "the question"))
    (request,) = messages.requests
    assert request["model"] == "test-model"
    assert request["max_tokens"] == 123
    assert request["system"] == "the rules"
    assert request["messages"] == [{"role": "user", "content": "the question"}]


def test_refusal_fallback_is_on_by_default() -> None:
    messages = FakeMessages()
    list(provider(messages).stream("s", "u"))
    request = messages.requests[0]
    assert request["betas"] == [FALLBACK_BETA]
    assert request["fallbacks"] == "default"


def test_refusal_fallback_can_be_switched_off() -> None:
    messages = FakeMessages()
    list(provider(messages, refusal_fallback=False).stream("s", "u"))
    request = messages.requests[0]
    assert request["betas"] is anthropic.omit
    assert request["fallbacks"] is anthropic.omit


def test_a_refusal_is_raised_after_any_text() -> None:
    messages = FakeMessages(pieces=["I can't"], stop_reason="refusal")
    seen: list[str] = []
    with pytest.raises(LLMRefusal):
        for piece in provider(messages).stream("s", "u"):
            seen.append(piece)
    assert seen == ["I can't"]


def test_sdk_errors_become_llm_errors() -> None:
    messages = FakeMessages(fail=anthropic.AnthropicError("connection reset"))
    with pytest.raises(LLMError, match="connection reset"):
        list(provider(messages).stream("s", "u"))


def test_model_name_is_exposed() -> None:
    assert provider(FakeMessages()).model_name == "test-model"
