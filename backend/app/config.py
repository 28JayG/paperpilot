"""Typed application settings, read from environment variables (and `.env` in development)."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, PostgresDsn, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Repo-root .env (when run from backend/) and a local one; later files win. Real env vars
    # always beat both, which is how docker-compose and production inject config.
    model_config = SettingsConfigDict(
        env_file=("../.env", ".env"), env_file_encoding="utf-8", extra="ignore"
    )

    database_url: PostgresDsn = Field(
        default=PostgresDsn("postgresql+psycopg://paperpilot:paperpilot@localhost:5433/paperpilot"),
        description="SQLAlchemy URL. Must use the psycopg (v3) driver.",
    )

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    # BGE models are trained "asymmetrically": queries get this instruction prefix, passages don't.
    embedding_query_instruction: str = "Represent this sentence for searching relevant passages: "
    embedding_batch_size: int = Field(default=32, ge=1)

    # bge-small reads at most 512 tokens (incl. 2 special tokens); longer input is silently cut.
    chunk_max_tokens: int = Field(default=480, ge=32)
    chunk_overlap_tokens: int = Field(default=64, ge=0)

    # Read from ANTHROPIC_API_KEY. Optional: without it the SDK falls back to its own credential
    # lookup (e.g. a sign-in made with `ant auth login`). SecretStr keeps it out of logs and repr.
    # Which LLM backend answers questions. "ollama" runs a model locally for free (no key);
    # "anthropic" calls the Claude API (needs ANTHROPIC_API_KEY); "stub" returns a fixed answer
    # for tests and offline demos (no network, no model). Swappable via LLM_PROVIDER because all
    # implement the same LLMProvider interface.
    llm_provider: Literal["ollama", "anthropic", "stub"] = "ollama"
    llm_max_tokens: int = Field(default=1024, ge=256)

    # --- Local provider (Ollama) ---
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"
    ollama_timeout_seconds: float = Field(default=120.0, gt=0)

    # --- Anthropic provider (only used when LLM_PROVIDER=anthropic) ---
    # SecretStr keeps the key out of logs and repr. Optional: without it the SDK falls back to
    # its own credential lookup (e.g. a sign-in made with `ant auth login`).
    anthropic_api_key: SecretStr | None = None
    anthropic_model: str = "claude-opus-5-5"
    # If the model declines a request, let Anthropic retry it on a substitute model.
    anthropic_refusal_fallback: bool = True

    # How many chunks to send the LLM (top_k) and how many each search returns before fusion
    # (candidates). Keep candidates <= 40: pgvector's HNSW search looks at ~40 by default
    # (see MAX_CANDIDATES in app.retrieval.retriever), so a larger value returns fewer rows.
    retrieval_top_k: int = Field(default=6, ge=1)
    retrieval_candidates: int = Field(default=20, ge=1, le=40)

    max_upload_mb: int = Field(default=25, ge=1)
    cors_origins: list[str] = ["http://localhost:3000"]

    @model_validator(mode="after")
    def _overlap_smaller_than_chunk(self) -> "Settings":
        if self.chunk_overlap_tokens >= self.chunk_max_tokens:
            raise ValueError("CHUNK_OVERLAP_TOKENS must be smaller than CHUNK_MAX_TOKENS")
        return self

    @model_validator(mode="after")
    def _top_k_fits_in_candidates(self) -> "Settings":
        if self.retrieval_top_k > self.retrieval_candidates:
            raise ValueError("RETRIEVAL_TOP_K must not exceed RETRIEVAL_CANDIDATES")
        return self

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()
