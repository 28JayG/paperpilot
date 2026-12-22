"""The evaluation set: questions paired with the corpus paper that should answer each one.

`expected` is a CorpusPaper.key. A retrieval is a "hit" when a chunk from that paper appears in
the retrieved results.
"""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class EvalCase:
    question: str
    expected: str  # the corpus key whose paper should be retrieved


DATASET: list[EvalCase] = [
    EvalCase("How does self-attention decide which tokens to focus on?", "transformer"),
    EvalCase("What are the query, key, and value vectors used for?", "transformer"),
    EvalCase("Why can Transformers be trained in parallel?", "transformer"),
    EvalCase("How does the model know the order of the tokens?", "transformer"),
    EvalCase("What problem does retrieval-augmented generation solve?", "rag"),
    EvalCase("How are dense and keyword search results combined into one ranking?", "rag"),
    EvalCase("Why does grounding an answer in sources reduce hallucination?", "rag"),
    EvalCase("How is cosine distance used to find similar embeddings?", "pgvector"),
    EvalCase("How does an HNSW index make nearest-neighbor search fast?", "pgvector"),
    EvalCase("What is the trade-off of approximate nearest-neighbor search?", "pgvector"),
]
