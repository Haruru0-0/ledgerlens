from pathlib import Path
from typing import Any

import pytest

from ledgerlens import retrieve
from ledgerlens.agent.search import SearchTool, ToolInputError, build_agent_retriever
from ledgerlens.cache import DiskCache
from ledgerlens.config import Settings, load_companies
from ledgerlens.embed import SparseVec
from ledgerlens.models import Chunk, Filters, SearchHit
from ledgerlens.rerank import CohereReranker, NoRerank, RerankQuotaExceeded
from ledgerlens.retrieve import Retriever

COMPANIES, YEARS = load_companies()


def make_hit(i: int) -> SearchHit:
    chunk = Chunk(f"c{i}", "a", "AAPL", 2024, "7", "t", "u", "x", 0, 1, "fixed500t")
    return SearchHit(chunk=chunk, score=1.0 - i / 100)


class FakeRetriever:
    def __init__(self, hits: list[SearchHit] | None = None) -> None:
        self.hits = [make_hit(i) for i in range(3)] if hits is None else hits
        self.calls: list[tuple[str, Filters | None, int, int]] = []

    def search(
        self, query: str, filters: Filters | None = None, k: int = 10, candidates: int = 30
    ) -> list[SearchHit]:
        self.calls.append((query, filters, k, candidates))
        return self.hits[:k]


def tool(retriever: Any = None, max_rewrites: int = 2) -> SearchTool:
    return SearchTool(
        retriever or FakeRetriever(),
        COMPANIES,
        YEARS,
        k=4,
        candidates=25,
        max_rewrites=max_rewrites,
    )


SAME = "Same search as before. Use different words, or answer with what you have."


def test_rephrased_search_is_a_rewrite():
    t = tool()
    first = t.search("busiest quarter", ["apple"])
    assert first.rewrite is False and t.rewrites == 0
    second = t.search("seasonality net sales", ["apple"])
    assert second.rewrite is True and t.rewrites == 1


def test_rewrites_are_capped_per_filter_set():
    retriever = FakeRetriever()
    t = tool(retriever, max_rewrites=2)
    t.search("one", ["apple"])
    t.search("two", ["apple"])
    assert t.search("three", ["apple"]).rewrite is True
    with pytest.raises(ToolInputError) as e:
        t.search("four", ["apple"])
    assert str(e.value) == (
        "No more rephrased searches for these filters (limit 2). Answer with what you have."
    )
    assert t.rewrites == 2 and len(retriever.calls) == 3


def test_other_filters_are_not_a_rewrite():
    t = tool()
    t.search("busiest quarter", ["apple"])
    assert t.search("busiest quarter", ["microsoft"]).rewrite is False
    assert t.search("seasonality", None, [2023]).rewrite is False
    assert t.rewrites == 0


def test_identical_search_does_not_call_the_retriever_again():
    retriever = FakeRetriever()
    t = tool(retriever)
    first = t.search("Busiest  Quarter", ["apple"])
    again = t.search(" busiest quarter ", ["AAPL"])
    assert len(retriever.calls) == 1
    assert [h.chunk.id for h in again.hits] == [h.chunk.id for h in first.hits]
    assert again.note == SAME and again.rewrite is False and t.rewrites == 0


def test_no_rewrites_allowed():
    retriever = FakeRetriever()
    t = tool(retriever, max_rewrites=0)
    t.search("busiest quarter", ["apple"])
    with pytest.raises(ToolInputError, match="limit 0"):
        t.search("seasonality net sales", ["apple"])
    assert len(retriever.calls) == 1 and t.rewrites == 0


def tickers(*names: str) -> list[str] | None:
    return tool().resolve_filters(list(names), None, None).tickers


def test_resolves_names_and_tickers():
    assert tickers("apple", "JP Morgan", "jnj") == ["AAPL", "JPM", "JNJ"]


@pytest.mark.parametrize(
    ("name", "ticker"),
    [
        ("Alphabet", "GOOGL"),
        ("Google", "GOOGL"),
        ("GOOG", "GOOGL"),
        ("googl", "GOOGL"),
        ("Exxon", "XOM"),
        ("Exxon Mobil", "XOM"),
        ("ExxonMobil Corporation", "XOM"),
        ("Walmart", "WMT"),
        ("Wal-Mart Stores", "WMT"),
        ("J&J", "JNJ"),
        ("Johnson and Johnson", "JNJ"),
        ("Johnson & Johnson", "JNJ"),
        ("JPMorgan Chase", "JPM"),
        ("JPMorgan Chase & Co.", "JPM"),
        ("jpmorgan chase", "JPM"),
        ("Microsoft Corp", "MSFT"),
        ("Apple Inc.", "AAPL"),
        ("Amazon.com", "AMZN"),
        ("nvidia", "NVDA"),
        ("Tesla", "TSLA"),
    ],
)
def test_resolves_every_company(name, ticker):
    assert tickers(name) == [ticker]


@pytest.mark.parametrize("name", ["Meta", "pineapple", "a", "son", "J", "Morgan Stanley", ""])
def test_unknown_or_ambiguous_company_lists_the_choices(name):
    with pytest.raises(ToolInputError) as e:
        tickers(name)
    assert "AAPL (Apple)" in str(e.value) and "WMT (Walmart)" in str(e.value)


def test_duplicates_are_dropped():
    assert tickers("Apple", "AAPL", "MSFT") == ["AAPL", "MSFT"]


def test_years_outside_the_range():
    with pytest.raises(ToolInputError, match="2020-2024"):
        tool().resolve_filters(None, [2019], None)
    assert tool().resolve_filters(None, [2024, 2020, 2024], None).years == [2024, 2020]


@pytest.mark.parametrize(
    ("raw", "items"),
    [("item 1a", ["1A"]), ("Item 7", ["7"]), ("7A", ["7A"]), ("ITEM 07.", ["7"]), ("", None)],
)
def test_item(raw, items):
    assert tool().resolve_filters(None, None, raw).items == items


@pytest.mark.parametrize(
    ("raw", "items"),
    [
        ("Item 1A Risk Factors", ["1A"]),
        ("1A Risk Factors", ["1A"]),
        ("Item 1A. Risk Factors", ["1A"]),
        ("Item 7 - Management's Discussion", ["7"]),
        ("Item 1 Business", ["1"]),
        ("item7", ["7"]),
        ("1 A", ["1A"]),
    ],
)
def test_item_with_its_title(raw, items):
    assert tool().resolve_filters(None, None, raw).items == items


@pytest.mark.parametrize("raw", ["1D", "Risk Factors", "123", "item", "0", "Item 00", "1AB"])
def test_bad_item(raw):
    with pytest.raises(ToolInputError, match="Item"):
        tool().resolve_filters(None, None, raw)


def test_two_companies_in_one_entry_says_one_per_entry():
    with pytest.raises(ToolInputError, match="Give one company per entry"):
        tickers("Apple and Microsoft")


def test_empty_lists_mean_no_filter():
    assert tool().resolve_filters([], [], None) == Filters()


def test_search_passes_k_candidates_and_filters():
    fake = FakeRetriever()
    outcome = tool(fake).search(" margins ", ["apple"], [2023], "Item 7")
    filters = Filters(tickers=["AAPL"], years=[2023], items=["7"])
    assert fake.calls == [("margins", filters, 4, 25)]
    assert outcome.filters == filters and len(outcome.hits) == 3 and outcome.note is None


def test_search_without_hits_has_a_note():
    outcome = tool(FakeRetriever([])).search("q")
    assert outcome.hits == [] and outcome.note


@pytest.mark.parametrize("query", ["", "   "])
def test_empty_query(query):
    with pytest.raises(ToolInputError, match="query"):
        tool().search(query)


def test_company_name():
    assert tool().company_name("JNJ") == "Johnson & Johnson"
    assert tool().company_name("ZZZ") == "ZZZ"


# --- build_agent_retriever ---------------------------------------------------------


class FakeQdrantClient:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


class FakeBm25:
    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir


@pytest.fixture
def offline(monkeypatch):
    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("no local model may be loaded")

    monkeypatch.setattr(retrieve, "QdrantClient", FakeQdrantClient)
    monkeypatch.setattr(retrieve, "Bm25Embedder", FakeBm25)
    monkeypatch.setattr("ledgerlens.rerank.TextCrossEncoder", forbidden)
    monkeypatch.setattr("ledgerlens.embed.TextEmbedding", forbidden)
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)


def build(tmp_path: Path, key: str | None, **kwargs: Any) -> Retriever:
    # reranker="local" must not matter: the agent never uses the local model.
    s = Settings(_env_file=None, cohere_api_key=key, reranker="local", data_dir=tmp_path)
    return build_agent_retriever(s, DiskCache(tmp_path / "c.db"), **kwargs)


def test_build_with_key(offline, tmp_path):
    r = build(tmp_path, "test")
    assert isinstance(r.reranker, CohereReranker) and isinstance(r.fallback, NoRerank)
    assert isinstance(r.sparse, FakeBm25)


def test_build_with_key_and_no_fallback(offline, tmp_path):
    r = build(tmp_path, "test", rerank_fallback=False)
    assert isinstance(r.reranker, CohereReranker) and r.fallback is None


def test_build_without_key(offline, tmp_path):
    r = build(tmp_path, None)
    assert r.reranker is None and r.fallback is None and isinstance(r.sparse, FakeBm25)


class FakeStore:
    def search(self, dense_q: Any, sparse_q: Any, filters: Any, limit: int) -> list[SearchHit]:
        return [make_hit(i) for i in range(limit)]


class FakeDense:
    def embed_query(self, text: str) -> list[float]:
        return [1.0]


class FakeSparse:
    def embed_query(self, text: str) -> SparseVec:
        return [1], [1.0]


class QuotaReranker:
    def __init__(self) -> None:
        self.calls = 0

    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        self.calls += 1
        raise RerankQuotaExceeded("trial limit")


def offline_parts(r: Retriever) -> QuotaReranker:
    r.store, r.dense, r.sparse = FakeStore(), FakeDense(), FakeSparse()  # type: ignore[assignment]
    quota = QuotaReranker()
    r.reranker = quota
    return quota


def test_quota_keeps_hybrid_order(offline, tmp_path):
    r = build(tmp_path, "test")
    quota = offline_parts(r)
    for _ in range(2):
        assert [h.chunk.id for h in r.search("q", k=3)] == ["c0", "c1", "c2"]
    assert quota.calls == 1


def test_quota_without_fallback_raises(offline, tmp_path):
    r = build(tmp_path, "test", rerank_fallback=False)
    offline_parts(r)
    with pytest.raises(RerankQuotaExceeded):
        r.search("q", k=3)


def test_reordered_filters_are_the_same_filters():
    retriever = FakeRetriever()
    t = tool(retriever)
    t.search("one", ["apple", "microsoft"], [2022, 2023])
    again = t.search("one", ["microsoft", "apple", "AAPL"], [2023, 2022, 2022])
    assert again.note == SAME and len(retriever.calls) == 1
    assert t.search("two", ["microsoft", "apple"], [2023, 2022]).rewrite is True


def test_zero_cap_holds_with_reordered_filters():
    retriever = FakeRetriever()
    t = tool(retriever, max_rewrites=0)
    t.search("a", ["apple", "microsoft"], [2022, 2023])
    with pytest.raises(ToolInputError, match="limit 0"):
        t.search("b", ["microsoft", "apple"], [2023, 2022])
    assert len(retriever.calls) == 1


def test_refused_rephrase_is_not_recorded():
    retriever = FakeRetriever()
    t = tool(retriever, max_rewrites=0)
    t.search("a", ["apple"])
    for _ in range(2):
        with pytest.raises(ToolInputError, match="No more rephrased"):
            t.search("b", ["apple"])
    assert len(retriever.calls) == 1
