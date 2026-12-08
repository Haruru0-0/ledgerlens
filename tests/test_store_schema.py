"""The vector schema check of `QdrantStore`, against an in-memory Qdrant (no server)."""

import pytest
from qdrant_client import QdrantClient, models

from ledgerlens.store import CollectionMismatch, QdrantStore


def test_matching_collection_passes() -> None:
    client = QdrantClient(":memory:")
    store = QdrantStore(client, "c", 4)
    store.ensure_collection()
    store.check_schema()
    store.ensure_collection()  # an existing, matching collection is fine


def test_wrong_dim_is_refused() -> None:
    client = QdrantClient(":memory:")
    QdrantStore(client, "c", 4).ensure_collection()
    with pytest.raises(CollectionMismatch, match=r"4.*8"):
        QdrantStore(client, "c", 8).check_schema()


def test_foreign_collection_is_refused_and_left_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    client = QdrantClient(":memory:")
    client.create_collection(
        "other", vectors_config=models.VectorParams(size=4, distance=models.Distance.COSINE)
    )
    indexed: list[str] = []
    monkeypatch.setattr(client, "create_payload_index", lambda name, *a, **k: indexed.append(name))
    with pytest.raises(CollectionMismatch, match="other"):
        QdrantStore(client, "other", 4).ensure_collection()
    assert client.count("other").count == 0
    assert indexed == []  # no payload index was added


def test_wrong_distance_is_refused() -> None:
    client = QdrantClient(":memory:")
    client.create_collection(
        "c",
        vectors_config={"dense": models.VectorParams(size=4, distance=models.Distance.DOT)},
        sparse_vectors_config={"bm25": models.SparseVectorParams()},
    )
    with pytest.raises(CollectionMismatch, match="(?i)cosine"):
        QdrantStore(client, "c", 4).check_schema()


def test_missing_sparse_vector_is_refused() -> None:
    client = QdrantClient(":memory:")
    client.create_collection(
        "c",
        vectors_config={"dense": models.VectorParams(size=4, distance=models.Distance.COSINE)},
    )
    with pytest.raises(CollectionMismatch, match="bm25"):
        QdrantStore(client, "c", 4).check_schema()


def test_search_refuses_a_mismatched_collection() -> None:
    client = QdrantClient(":memory:")
    QdrantStore(client, "c", 4).ensure_collection()
    with pytest.raises(CollectionMismatch):
        QdrantStore(client, "c", 8).search([0.0] * 8, None, None, 5)


def test_search_checks_the_schema_once(monkeypatch: pytest.MonkeyPatch) -> None:
    client = QdrantClient(":memory:")
    store = QdrantStore(client, "c", 4)
    store.ensure_collection()
    calls: list[str] = []
    real = client.get_collection

    def counting(name: str) -> models.CollectionInfo:
        calls.append(name)
        return real(name)

    monkeypatch.setattr(client, "get_collection", counting)
    store.search([1.0, 0.0, 0.0, 0.0], None, None, 5)
    store.search([1.0, 0.0, 0.0, 0.0], None, None, 5)
    assert calls == ["c"]
