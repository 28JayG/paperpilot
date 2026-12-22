"""LLM access behind a small interface."""

from app.config import Settings
from app.llm.anthropic_provider import AnthropicProvider
from app.llm.base import LLMError, LLMProvider, LLMRefusal
from app.llm.ollama_provider import OllamaProvider
from app.llm.stub_provider import StubProvider

__all__ = ["LLMError", "LLMProvider", "LLMRefusal", "build_llm_provider"]


def build_llm_provider(settings: Settings) -> LLMProvider:
    """Construct the configured LLM provider. All satisfy the LLMProvider interface."""
    if settings.llm_provider == "stub":
        return StubProvider()
    if settings.llm_provider == "ollama":
        return OllamaProvider(
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
            max_tokens=settings.llm_max_tokens,
            timeout=settings.ollama_timeout_seconds,
        )
    key = settings.anthropic_api_key
    return AnthropicProvider(
        model=settings.anthropic_model,
        max_tokens=settings.llm_max_tokens,
        api_key=key.get_secret_value() if key else None,
        refusal_fallback=settings.anthropic_refusal_fallback,
    )
