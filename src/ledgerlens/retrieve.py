"""Search the chunk store and rerank the results."""

import logging
from typing import Literal, Protocol

from qdrant_client import QdrantClient

from ledgerlens.cache import DiskCache
from ledgerlens.config import Settings
from ledgerlens.embed import Bm25Embedder, SparseVec, build_dense_embedder
from ledgerlens.models import Filters, SearchHit
from ledgerlens.rerank import CohereReranker, LocalReranker, Reranker, RerankQuotaExceeded
from ledgerlens.store import QdrantStore

logger = logging.getLogger(__name__)

SearchMode = Literal["hybrid", "dense"]
RerankMode = Literal["none", "cohere", "local", "auto"]


class QueryEmbedder(Protocol):
    def embed_query(self, text: str) -> list[float]: ...


class SparseQueryEmbedder(Protocol):
    def embed_query(self, text: str) -> SparseVec: ...


class Retriever:
    """Fetch candidates from the store, then rerank them."""

    def __init__(
        self,
        store: QdrantStore,
        dense: QueryEmbedder,
        sparse: SparseQueryEmbedder | None,
        reranker: Reranker | None,
        fallback: Reranker | None = None,
    ) -> None:
        self.store = store
        self.dense = dense
        self.sparse = sparse
        self.reranker = reranker
        self.fallback = fallback

    def search(
        self,
        query: str,
        filters: Filters | None = None,
        k: int = 10,
        candidates: int = 30,
    ) -> list[SearchHit]:
        """Return the best `k` chunks for `query`.

        The store is asked for `candidates` chunks (at least `k`), by hybrid search if
        there is a sparse embedder. Once the reranker runs out of quota, the fallback
        replaces it for the life of this object.
        """
        sparse_q = None if self.sparse is None else self.sparse.embed_query(query)
        hits = self.store.search(
            self.dense.embed_query(query), sparse_q, filters, max(candidates, k)
        )
        if self.reranker is None:
            return hits[:k]
        try:
            return self.reranker.rerank(query, hits, k)
        except RerankQuotaExceeded as e:
            if self.fallback is None:
                raise
            logger.warning("Reranker quota exceeded, falling back to the other reranker: %s", e)
            self.reranker, self.fallback = self.fallback, None
            return self.reranker.rerank(query, hits, k)


def build_retriever(
    s: Settings,
    cache: DiskCache,
    mode: SearchMode = "hybrid",
    rerank: RerankMode | None = None,
) -> Retriever:
    """Wire a `Retriever` from the settings.

    `rerank` defaults to `s.reranker`. "auto" is Cohere with the local model as the
    fallback if there is a Cohere key, and the local model alone otherwise.
    """
    reranker, fallback = _build_rerankers(s, cache, rerank or s.reranker)
    dense = build_dense_embedder(s, cache)
    sparse = Bm25Embedder(s.model_dir) if mode == "hybrid" else None
    store = QdrantStore(QdrantClient(url=s.qdrant_url), s.collection, s.embed_dim)
    return Retriever(store, dense, sparse, reranker, fallback)


def _build_rerankers(
    s: Settings, cache: DiskCache, rerank: RerankMode
) -> tuple[Reranker | None, Reranker | None]:
    """The reranker for this mode and its fallback."""
    if rerank == "none":
        return None, None
    if rerank == "cohere":
        return CohereReranker.from_settings(s, cache), None
    local = LocalReranker(s.local_reranker_model, s.model_dir)
    if rerank == "auto" and s.cohere_api_key:
        return CohereReranker.from_settings(s, cache), local
    return local, None
