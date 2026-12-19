"""LLMProvider backed by Anthropic's Claude API."""

from collections.abc import Iterator

import anthropic

from app.llm.base import LLMError, LLMRefusal

# Opt-in server-side retry: if the model declines a request, Anthropic re-runs it on a
# substitute model and the stream simply continues (see "Refusal Fallbacks" in the API docs).
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class AnthropicProvider:
    def __init__(
        self,
        *,
        model: str,
        max_tokens: int,
        api_key: str | None = None,
        refusal_fallback: bool = True,
        client: anthropic.Anthropic | None = None,
    ) -> None:
        # With no explicit key the SDK resolves credentials itself (ANTHROPIC_API_KEY, or a
        # sign-in made with `ant auth login`). `client` exists so tests can inject a fake.
        self._client = client or anthropic.Anthropic(api_key=api_key)
        self._model = model
        self._max_tokens = max_tokens
        self._refusal_fallback = refusal_fallback

    @property
    def model_name(self) -> str:
        return self._model

    def stream(self, system: str, user: str) -> Iterator[str]:
        try:
            with self._client.beta.messages.stream(
                model=self._model,
                max_tokens=self._max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                betas=[FALLBACK_BETA] if self._refusal_fallback else anthropic.omit,
                fallbacks="default" if self._refusal_fallback else anthropic.omit,
            ) as stream:
                yield from stream.text_stream
                final = stream.get_final_message()
        except anthropic.AuthenticationError as exc:
            raise LLMError("The LLM API key is missing or invalid") from exc
        except anthropic.RateLimitError as exc:
            raise LLMError("The LLM provider is rate limiting requests; try again shortly") from exc
        except (
            anthropic.AnthropicError
        ) as exc:  # connection problems, server errors, no credentials
            raise LLMError(f"The LLM request failed: {exc}") from exc

        if final.stop_reason == "refusal":
            raise LLMRefusal("The model declined to answer this request")
