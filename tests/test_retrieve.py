import logging
from pathlib import Path
from typing import Any

import pytest

from ledgerlens import retrieve
from ledgerlens.cache import DiskCache
from ledgerlens.config import Settings
from ledgerlens.embed import GeminiEmbedder, LocalEmbedder, SparseVec
from ledgerlens.models import Chunk, Filters, SearchHit
from ledgerlens.rerank import CohereReranker, LocalReranker, RerankQuotaExceeded
from ledgerlens.retrieve import Retriever, build_retriever


class FakeStore:
    def __init__(self, n: int) -> None:
        self.hits = [
            SearchHit(
                chunk=Chunk(f"c{i}", "a", "AAPL", 2024, "7", "t", "u", "x", 0, 1, "fixed500"),
                score=1.0 - i / 100,
            )
            for i in range(n)
        ]
        self.calls: list[tuple[list[float], SparseVec | None, Filters | None, int]] = []

    def search(
        self,
        dense_q: list[float],
        sparse_q: SparseVec | None,
        filters: Filters | None,
        limit: int,
    ) -> list[SearchHit]:
        self.calls.append((dense_q, sparse_q, filters, limit))
        return self.hits[:limit]


class FakeDense:
    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]


class FakeSparse:
    def embed_query(self, text: str) -> SparseVec:
        return [7], [1.0]


class FakeReranker:
    def __init__(self) -> None:
        self.calls = 0

    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        self.calls += 1
        return hits[::-1][:top_k]


class QuotaReranker:
    def __init__(self) -> None:
        self.calls = 0

    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        self.calls += 1
        raise RerankQuotaExceeded("out of calls")


def test_retriever_reranks_to_k():
    r = Retriever(FakeStore(30), FakeDense(), None, FakeReranker())
    hits = r.search("q", k=5)
    assert len(hits) == 5 and hits[0].chunk.id == "c29"


def test_retriever_passes_vectors_filters_and_candidates():
    store = FakeStore(30)
    filters = Filters(tickers=["AAPL"])
    Retriever(store, FakeDense(), FakeSparse(), None).search("q", filters, k=5, candidates=20)
    assert store.calls == [([1.0, 0.0], ([7], [1.0]), filters, 20)]


def test_retriever_defaults_and_dense_only():
    store = FakeStore(30)
    assert len(Retriever(store, FakeDense(), None, None).search("q")) == 10
    assert store.calls[0][1:] == (None, None, 30)


def test_retriever_fetches_at_least_k():
    assert len(Retriever(FakeStore(60), FakeDense(), None, None).search("q", k=40)) == 40


def test_quota_falls_back_and_sticks(caplog):
    primary = QuotaReranker()
    fb = FakeReranker()
    r = Retriever(FakeStore(30), FakeDense(), None, primary, fallback=fb)
    with caplog.at_level(logging.WARNING):
        assert r.search("q", k=5)[0].chunk.id == "c29"
        r.search("q", k=5)
    assert primary.calls == 1
    assert fb.calls == 2 and caplog.text.count("falling back") == 1


def test_quota_without_fallback_raises():
    with pytest.raises(RerankQuotaExceeded):
        Retriever(FakeStore(30), FakeDense(), None, QuotaReranker()).search("q")


def test_no_reranker_returns_first_k():
    hits = Retriever(FakeStore(30), FakeDense(), None, None).search("q", k=3)
    assert [h.chunk.id for h in hits] == ["c0", "c1", "c2"]


class FakeQdrantClient:
    """Has no methods, so building a retriever cannot read or write a collection."""

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


class FakeBm25:
    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir


@pytest.fixture
def offline(monkeypatch):
    """No Qdrant server, no BM25 download, and the cross-encoder must stay unloaded."""

    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("the local model must not be loaded on construction")

    monkeypatch.setattr(retrieve, "QdrantClient", FakeQdrantClient)
    monkeypatch.setattr(retrieve, "Bm25Embedder", FakeBm25)
    monkeypatch.setattr("ledgerlens.rerank.TextCrossEncoder", forbidden)
    monkeypatch.setattr("ledgerlens.embed.TextEmbedding", forbidden)
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)


def build(tmp_path, cohere_key: str | None = None, reranker: str = "auto", **kwargs: Any):
    s = Settings(
        _env_file=None,
        cohere_api_key=cohere_key,
        reranker=reranker,
        data_dir=tmp_path,
    )
    return build_retriever(s, DiskCache(tmp_path / "c.db"), **kwargs)


def test_build_auto_with_cohere_key(offline, tmp_path):
    r = build(tmp_path, cohere_key="test")
    assert isinstance(r.reranker, CohereReranker)
    assert isinstance(r.fallback, LocalReranker)
    assert isinstance(r.sparse, FakeBm25) and r.sparse.model_dir == tmp_path / "models"
    assert r.fallback.model_dir == tmp_path / "models"
    assert isinstance(r.dense, LocalEmbedder)
    assert r.store.collection == "chunks_fixed500t_bge-base-en-v1.5" and r.store.dim == 768
    assert r.store.client.kwargs == {"url": "http://127.0.0.1:6333"}


def test_build_auto_without_cohere_key(offline, tmp_path):
    r = build(tmp_path)
    assert isinstance(r.reranker, LocalReranker) and r.fallback is None
    assert r.reranker.model_name == "BAAI/bge-reranker-base"
    assert r.reranker.model_dir == tmp_path / "models"


@pytest.mark.parametrize(
    ("rerank", "expected"),
    [("none", type(None)), ("local", LocalReranker), ("cohere", CohereReranker)],
)
def test_build_explicit_rerank(offline, tmp_path, rerank, expected):
    r = build(tmp_path, cohere_key="test", rerank=rerank)
    assert type(r.reranker) is expected and r.fallback is None


def test_build_none_uses_settings(offline, tmp_path):
    assert build(tmp_path, reranker="none").reranker is None


def test_build_dense_mode_has_no_sparse(offline, tmp_path):
    assert build(tmp_path, mode="dense").sparse is None


def test_build_cohere_without_key(offline, tmp_path):
    with pytest.raises(ValueError, match="COHERE_API_KEY"):
        build(tmp_path, rerank="cohere")


def test_build_with_the_gemini_provider(offline, tmp_path, monkeypatch):
    monkeypatch.setattr("ledgerlens.embed.genai.Client", lambda *, api_key: object())
    s = Settings(
        _env_file=None,
        embed_provider="gemini",
        gemini_api_key="test",
        reranker="none",
        data_dir=tmp_path,
    )
    r = build_retriever(s, DiskCache(tmp_path / "c.db"))
    assert isinstance(r.dense, GeminiEmbedder) and r.store.collection == "chunks_fixed500"
