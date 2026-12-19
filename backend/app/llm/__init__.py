"""LLM access behind a small interface."""

from app.config import Settings
from app.llm.anthropic_provider import AnthropicProvider
from app.llm.base import LLMError, LLMProvider, LLMRefusal

__all__ = ["LLMError", "LLMProvider", "LLMRefusal", "build_llm_provider"]


def build_llm_provider(settings: Settings) -> LLMProvider:
    key = settings.anthropic_api_key
    return AnthropicProvider(
        model=settings.llm_model,
        max_tokens=settings.llm_max_tokens,
        api_key=key.get_secret_value() if key else None,
        refusal_fallback=settings.llm_refusal_fallback,
    )
