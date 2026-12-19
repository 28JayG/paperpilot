"""Typed application settings, read from environment variables (and `.env` in development)."""

from functools import lru_cache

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
    anthropic_api_key: SecretStr | None = None
    llm_model: str = "claude-opus-5-5"
    llm_max_tokens: int = Field(default=4096, ge=256)
    # If the model declines a request, let Anthropic retry it on a substitute model.
    llm_refusal_fallback: bool = True

    max_upload_mb: int = Field(default=25, ge=1)
    cors_origins: list[str] = ["http://localhost:3000"]

    @model_validator(mode="after")
    def _overlap_smaller_than_chunk(self) -> "Settings":
        if self.chunk_overlap_tokens >= self.chunk_max_tokens:
            raise ValueError("CHUNK_OVERLAP_TOKENS must be smaller than CHUNK_MAX_TOKENS")
        return self

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()
