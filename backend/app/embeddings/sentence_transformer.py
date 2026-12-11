"""Local embeddings via sentence-transformers (default: BAAI/bge-small-en-v1.5, 384-dim)."""

from collections.abc import Sequence

from sentence_transformers import SentenceTransformer

from app.embeddings.base import TokenSpan

# The model adds [CLS] and [SEP] around every input; those count against max_seq_length.
_SPECIAL_TOKENS = 2


class SentenceTransformerEmbedder:
    def __init__(
        self,
        model_name: str,
        *,
        query_instruction: str = "",
        batch_size: int = 32,
        device: str | None = None,
    ) -> None:
        self._model_name = model_name
        self._query_instruction = query_instruction
        self._batch_size = batch_size
        self._model = SentenceTransformer(model_name, device=device)

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        dim = self._model.get_embedding_dimension()
        if dim is None:
            raise RuntimeError(f"{self._model_name} does not report an embedding dimension")
        return int(dim)

    @property
    def max_input_tokens(self) -> int:
        max_len = self._model.max_seq_length
        if max_len is None:
            raise RuntimeError(f"{self._model_name} does not report a max sequence length")
        return int(max_len) - _SPECIAL_TOKENS

    def token_spans(self, text: str) -> list[TokenSpan]:
        # verbose=False: we tokenize whole pages on purpose, so skip the "too long" warning.
        encoded = self._model.tokenizer(
            text, add_special_tokens=False, return_offsets_mapping=True, verbose=False
        )
        return [(int(start), int(end)) for start, end in encoded["offset_mapping"]]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._model.encode(
            list(texts),
            batch_size=self._batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [[float(x) for x in row] for row in vectors]

    def embed_query(self, text: str) -> list[float]:
        vector = self._model.encode(
            [text],
            prompt=self._query_instruction,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0]
        return [float(x) for x in vector]
