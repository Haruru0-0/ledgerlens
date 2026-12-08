"""Integration tests for the Qdrant store. They need a running Qdrant server.

The server may hold collections of other projects, so every test works in its own
uniquely named collection and deletes only that one.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from uuid import uuid4

import pytest
from qdrant_client import QdrantClient, models

from ledgerlens.chunking import chunk_id
from ledgerlens.config import Settings
from ledgerlens.embed import SparseVec
from ledgerlens.models import Chunk, Filters
from ledgerlens.store import QdrantStore

pytestmark = pytest.mark.integration

DIM = 4
WORDS = {"supply": 10, "revenue": 20, "cybersecurity": 30}


def sparse_for(word: str) -> SparseVec:
    return [WORDS[word]], [1.0]


def make_chunk(ticker: str, year: int, item: str, text: str, start: int = 0) -> Chunk:
    accession = f"{ticker}-{year}"
    return Chunk(
        id=chunk_id(accession, item, start, "fixed500"),
        accession=accession,
        ticker=ticker,
        fiscal_year=year,
        item=item,
        title=f"Item {item}",
        url=f"https://example.com/{accession}",
        text=text,
        start_char=start,
        end_char=start + len(text),
        strategy="fixed500",
    )


@dataclass(frozen=True)
class Loaded:
    chunks: list[Chunk]
    # Closest to chunk 0, then chunk 1, then chunk 2.
    q_vec: list[float]
    # Orthogonal to the cybersecurity chunk (chunk 2).
    q_vec_far: list[float]

    def sparse_for(self, word: str) -> SparseVec:
        return sparse_for(word)


@pytest.fixture
def client() -> Iterator[QdrantClient]:
    client = QdrantClient(url=Settings().qdrant_url)
    yield client
    client.close()


@pytest.fixture
def collection(client: QdrantClient) -> Iterator[str]:
    name = f"ledgerlens_test_{uuid4().hex}"
    yield name
    client.delete_collection(name)


@pytest.fixture
def store(client: QdrantClient, collection: str) -> QdrantStore:
    store = QdrantStore(client, collection, DIM)
    store.ensure_collection()
    return store


@pytest.fixture
def chunks3() -> list[Chunk]:
    return [
        make_chunk("AAPL", 2023, "1A", "supply chain risk"),
        make_chunk("AAPL", 2022, "7", "revenue grew"),
        make_chunk("MSFT", 2023, "1A", "cybersecurity incidents"),
    ]


@pytest.fixture
def vecs3() -> list[list[float]]:
    return [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]


@pytest.fixture
def sparse3() -> list[SparseVec]:
    return [sparse_for("supply"), sparse_for("revenue"), sparse_for("cybersecurity")]


@pytest.fixture
def loaded(
    store: QdrantStore,
    chunks3: list[Chunk],
    vecs3: list[list[float]],
    sparse3: list[SparseVec],
) -> Loaded:
    store.upsert(chunks3, vecs3, sparse3)
    return Loaded(chunks3, q_vec=[0.8, 0.6, 0.1, 0.0], q_vec_far=[0.8, 0.6, 0.0, 0.0])


def test_ensure_collection_creates_the_schema_and_is_idempotent(
    store: QdrantStore, client: QdrantClient, collection: str
) -> None:
    store.ensure_collection()

    info = client.get_collection(collection)
    vectors = info.config.params.vectors
    assert isinstance(vectors, dict)
    assert vectors["dense"].size == DIM
    assert vectors["dense"].distance == models.Distance.COSINE
    sparse = info.config.params.sparse_vectors
    assert sparse is not None
    assert sparse["bm25"].modifier == models.Modifier.IDF
    assert {field: index.data_type for field, index in info.payload_schema.items()} == {
        "ticker": models.PayloadSchemaType.KEYWORD,
        "item": models.PayloadSchemaType.KEYWORD,
        "accession": models.PayloadSchemaType.KEYWORD,
        "fiscal_year": models.PayloadSchemaType.INTEGER,
    }


def test_upsert_is_idempotent(
    store: QdrantStore,
    chunks3: list[Chunk],
    vecs3: list[list[float]],
    sparse3: list[SparseVec],
) -> None:
    store.upsert(chunks3, vecs3, sparse3)
    store.upsert(chunks3, vecs3, sparse3)
    assert store.count() == 3


def test_upsert_sends_batches_of_256(
    store: QdrantStore, client: QdrantClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    sizes: list[int] = []
    real_upsert = client.upsert

    def spy(collection_name: str, points: list[models.PointStruct], **kwargs: bool) -> object:
        sizes.append(len(points))
        return real_upsert(collection_name, points, **kwargs)

    monkeypatch.setattr(client, "upsert", spy)
    chunks = [make_chunk("AAPL", 2023, "7", "revenue", start=i) for i in range(600)]

    store.upsert(chunks, [[1.0, 0.0, 0.0, 0.0]] * 600, [sparse_for("revenue")] * 600)

    assert sizes == [256, 256, 88]
    assert store.count() == 600


@pytest.mark.parametrize("short", ["chunks", "dense", "sparse"])
def test_upsert_rejects_unequal_lengths_and_writes_nothing(
    store: QdrantStore,
    chunks3: list[Chunk],
    vecs3: list[list[float]],
    sparse3: list[SparseVec],
    short: str,
) -> None:
    args = {"chunks": chunks3, "dense": vecs3, "sparse": sparse3}
    args[short] = args[short][:2]

    with pytest.raises(ValueError, match="same length"):
        store.upsert(**args)  # type: ignore[arg-type]

    assert store.count() == 0


def test_dense_search_ranks_by_cosine_and_returns_whole_chunks(
    store: QdrantStore, loaded: Loaded
) -> None:
    hits = store.search(loaded.q_vec, None, None, 10)

    assert [h.chunk for h in hits] == loaded.chunks
    assert hits[0].score > hits[1].score > hits[2].score


def test_search_respects_limit(store: QdrantStore, loaded: Loaded) -> None:
    assert len(store.search(loaded.q_vec, None, None, 2)) == 2
    assert len(store.search(loaded.q_vec, sparse_for("supply"), None, 2)) == 2


def test_filters_by_ticker_and_year(store: QdrantStore, loaded: Loaded) -> None:
    hits = store.search(loaded.q_vec, None, Filters(tickers=["AAPL"], years=[2023]), 10)
    assert hits and all(h.chunk.ticker == "AAPL" and h.chunk.fiscal_year == 2023 for h in hits)


def test_filter_lists_match_any_value(store: QdrantStore, loaded: Loaded) -> None:
    hits = store.search(loaded.q_vec, None, Filters(years=[2022, 2023], items=["1A"]), 10)
    assert [h.chunk for h in hits] == [loaded.chunks[0], loaded.chunks[2]]


@pytest.mark.parametrize(
    "filters",
    [Filters(tickers=[]), Filters(years=[]), Filters(items=[]), Filters([], [], [])],
)
@pytest.mark.parametrize("sparse_q", [None, sparse_for("supply")])
def test_empty_filter_lists_mean_no_condition(
    store: QdrantStore, loaded: Loaded, filters: Filters, sparse_q: SparseVec | None
) -> None:
    assert len(store.search(loaded.q_vec, sparse_q, filters, 10)) == 3


def test_unknown_ticker_returns_empty(store: QdrantStore, loaded: Loaded) -> None:
    assert store.search(loaded.q_vec, None, Filters(tickers=["ZZZZ"]), 10) == []


def test_hybrid_surfaces_keyword_match(store: QdrantStore, loaded: Loaded) -> None:
    dense_only = store.search(loaded.q_vec_far, None, None, 1)
    assert "cybersecurity" not in dense_only[0].chunk.text

    hits = store.search(loaded.q_vec_far, loaded.sparse_for("cybersecurity"), None, 1)

    assert "cybersecurity" in hits[0].chunk.text


def test_hybrid_applies_the_filter_to_both_searches(store: QdrantStore, loaded: Loaded) -> None:
    hits = store.search(
        loaded.q_vec, loaded.sparse_for("cybersecurity"), Filters(tickers=["AAPL"]), 10
    )
    assert {h.chunk.id for h in hits} == {loaded.chunks[0].id, loaded.chunks[1].id}


def test_hybrid_with_an_empty_sparse_query_keeps_dense_results(
    store: QdrantStore, loaded: Loaded
) -> None:
    # BM25 gives an empty vector for a query made only of stop words.
    hits = store.search(loaded.q_vec, ([], []), None, 10)
    assert [h.chunk for h in hits] == loaded.chunks


def test_count_and_delete_by_accession(store: QdrantStore, loaded: Loaded) -> None:
    extra = make_chunk("AAPL", 2023, "7", "more revenue", start=50)
    store.upsert([extra], [[0.0, 0.0, 0.0, 1.0]], [sparse_for("revenue")])
    assert store.count() == 4
    assert store.count("AAPL-2023") == 2
    assert store.count("unknown") == 0

    store.delete_accession("AAPL-2023")

    assert store.count("AAPL-2023") == 0
    assert store.count() == 2


def test_hybrid_breaks_score_ties_by_chunk_id(store: QdrantStore) -> None:
    # Identical vectors tie on both sides, so only the tie rule decides the order.
    chunks = [make_chunk("AAPL", 2023, "1A", f"same text {n}", start=n * 10) for n in range(8)]
    store.upsert(chunks, [[1.0, 0.0, 0.0, 0.0]] * 8, [sparse_for("supply")] * 8)
    expected = sorted(c.id for c in chunks)

    for _ in range(5):
        hits = store.search([1.0, 0.0, 0.0, 0.0], sparse_for("supply"), None, 8)
        assert [h.chunk.id for h in hits] == expected


def test_hybrid_fused_scores_follow_reciprocal_rank_fusion(
    store: QdrantStore, loaded: Loaded
) -> None:
    # "supply" matches chunk 0 only, and chunk 0 is also first on the dense side.
    hits = store.search(loaded.q_vec, loaded.sparse_for("supply"), None, 3)
    assert hits[0].chunk.id == loaded.chunks[0].id
    assert hits[0].score == pytest.approx(1 / 2 + 1 / 2)
    assert hits[1].score == pytest.approx(1 / 3)
