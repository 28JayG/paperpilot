"""A tiny, self-contained corpus of three short "papers" on distinct but overlapping topics.

Each paper is a few pages of plain text. They share some vocabulary on purpose (embeddings and
retrieval appear in more than one), so the evaluation is not trivially easy.
"""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CorpusPaper:
    key: str  # stable id used by the dataset to say which paper should be retrieved
    title: str
    pages: list[str]


CORPUS: list[CorpusPaper] = [
    CorpusPaper(
        key="transformer",
        title="The Transformer and Self-Attention",
        pages=[
            "The Transformer and Self-Attention\n\n"
            "Abstract. The Transformer is a neural network architecture built entirely on attention, "
            "with no recurrence or convolution. Its central mechanism, self-attention, lets every "
            "token in a sequence look at every other token when forming its representation.\n\n"
            "1. Self-attention. For each token the model produces three vectors: a query, a key, and "
            "a value. The relevance of one token to another is the similarity between a query and a "
            "key. Those similarities become weights, and each token's output is the weighted sum of "
            "the value vectors. In this way a word's representation depends on its context.",
            "2. Multi-head attention and parallelism. Multi-head attention runs several attention "
            "operations in parallel with different learned projections, so the model can attend to "
            "different kinds of relationships at once. Because every pair of tokens is compared "
            "independently, the computation is highly parallel, which is why Transformers train much "
            "faster than recurrent networks that must process tokens one after another.\n\n"
            "3. Positional information. Attention alone is order-agnostic, so the Transformer adds a "
            "positional encoding to each token embedding to tell the model where each token sits in "
            "the sequence.",
        ],
    ),
    CorpusPaper(
        key="rag",
        title="Retrieval-Augmented Generation for Question Answering",
        pages=[
            "Retrieval-Augmented Generation for Question Answering\n\n"
            "Abstract. Retrieval-augmented generation (RAG) grounds a language model in an external "
            "corpus. Instead of answering from parameters alone, the system first retrieves relevant "
            "passages and then conditions generation on them, which reduces hallucination and lets "
            "answers cite their sources.\n\n"
            "1. The problem. A language model asked a question from memory may produce a fluent but "
            "unsupported answer. Grounding the answer in retrieved passages means every claim can be "
            "traced back to a document, so a reader can verify it.",
            "2. Hybrid retrieval. Dense vector search matches passages by meaning, while sparse "
            "keyword search matches exact terms. Each covers the other's weakness, so many systems "
            "run both. Reciprocal rank fusion merges two ranked lists by summing, for each passage, "
            "one divided by a constant plus its rank in each list. A passage that ranks well in both "
            "lists rises to the top.\n\n"
            "3. Citations. Because the answer is built from specific retrieved passages, the system "
            "can show which passage supports each sentence, and can decline to answer when the "
            "retrieved passages do not contain the information.",
        ],
    ),
    CorpusPaper(
        key="pgvector",
        title="Vector Search with pgvector and HNSW",
        pages=[
            "Vector Search with pgvector and HNSW\n\n"
            "Abstract. Storing embeddings in a database turns semantic search into a nearest-neighbor "
            "problem. The pgvector extension adds a vector column type to Postgres and indexes it for "
            "fast similarity search.\n\n"
            "1. Distance. An embedding is a point in a high-dimensional space. Two texts are similar "
            "when their vectors point in a similar direction, which is measured with cosine distance. "
            "Ranking passages by cosine distance to the query vector returns the closest matches.",
            "2. The HNSW index. A brute-force scan compares the query with every stored vector, which "
            "is slow for large collections. A Hierarchical Navigable Small World index builds a "
            "layered graph of vectors so a search can hop toward the nearest neighbors while visiting "
            "only a fraction of the data.\n\n"
            "3. The approximate trade-off. HNSW is approximate: it occasionally misses a true nearest "
            "neighbor in exchange for much faster queries. A parameter controls how many candidates "
            "the search inspects, trading recall against speed.",
        ],
    ),
]
