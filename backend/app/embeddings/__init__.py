"""Embedding providers. Import `Embedder` for typing and `build_embedder` to construct one."""

from app.config import Settings
from app.embeddings.base import Embedder, TokenSpan
from app.models import EMBEDDING_DIM

__all__ = ["Embedder", "TokenSpan", "build_embedder"]


def build_embedder(settings: Settings) -> Embedder:
    """The single place that knows which embedding implementation is in use."""
    # Imported lazily: loading torch takes seconds and isn't needed by e.g. Alembic or unit tests.
    from app.embeddings.sentence_transformer import SentenceTransformerEmbedder

    embedder = SentenceTransformerEmbedder(
        settings.embedding_model,
        query_instruction=settings.embedding_query_instruction,
        batch_size=settings.embedding_batch_size,
    )
    if embedder.dimension != EMBEDDING_DIM:
        raise RuntimeError(
            f"{settings.embedding_model} produces {embedder.dimension}-dim vectors but the "
            f"database column is vector({EMBEDDING_DIM}). Add a migration before switching models."
        )
    if settings.chunk_max_tokens > embedder.max_input_tokens:
        raise RuntimeError(
            f"CHUNK_MAX_TOKENS={settings.chunk_max_tokens} exceeds what {settings.embedding_model} "
            f"reads ({embedder.max_input_tokens}); the end of each chunk would be silently dropped."
        )
    return embedder
