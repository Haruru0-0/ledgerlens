import json
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, ClassVar

import cohere
import httpx
import pytest
from cohere.errors import TooManyRequestsError, UnauthorizedError

from ledgerlens import rerank
from ledgerlens.cache import DiskCache
from ledgerlens.config import Settings
from ledgerlens.embed import ModelUnavailable
from ledgerlens.models import Chunk, SearchHit
from ledgerlens.ratelimit import RateLimiter
from ledgerlens.rerank import CohereReranker, LocalReranker, RerankQuotaExceeded


def make_hit(i: int, text: str) -> SearchHit:
    chunk = Chunk(f"c{i}", "a", "AAPL", 2024, "7", "t", "u", text, 0, len(text), "fixed500")
    return SearchHit(chunk=chunk, score=1.0 - i / 100)


# The longer the text, the higher the fake relevance score.
HITS = [make_hit(i, "x" * n) for i, n in enumerate([2, 5, 1, 4, 3])]


@dataclass
class Item:
    index: int
    relevance_score: float


@dataclass
class Response:
    results: list[Item]


class FakeCohere:
    def __init__(self) -> None:
        self.calls = 0
        self.requests: list[dict[str, Any]] = []
        # One entry is consumed per request; an exception is raised, None succeeds.
        self.script: list[Exception | None] = []

    def rerank(self, **kwargs: Any) -> Response:
        self.calls += 1
        self.requests.append(kwargs)
        error = self.script.pop(0) if self.script else None
        if error is not None:
            raise error
        items = [Item(i, len(d) / 10) for i, d in enumerate(kwargs["documents"])]
        return Response(sorted(items, key=lambda item: -item.relevance_score))


def make_cohere(client: Any, tmp_path: Path, limiter: RateLimiter | None = None) -> CohereReranker:
    return CohereReranker(
        client,
        "rerank-v3.5",
        DiskCache(tmp_path / "c.db"),
        limiter or RateLimiter(1000, 60),
        sleep=lambda s: None,
    )


def too_many() -> TooManyRequestsError:
    return TooManyRequestsError(body={"message": "You are using a Trial key, limited to 1000"})


def ids(hits: list[SearchHit]) -> list[str]:
    return [h.chunk.id for h in hits]


def test_cohere_returns_top_k_with_reranker_scores(tmp_path):
    fc = FakeCohere()
    hits = make_cohere(fc, tmp_path).rerank("q", HITS, 3)
    assert ids(hits) == ["c1", "c3", "c4"]
    assert [h.score for h in hits] == [0.5, 0.4, 0.3]
    request = fc.requests[0]
    assert request["model"] == "rerank-v3.5" and request["query"] == "q"
    assert request["documents"] == [h.chunk.text for h in HITS]


def test_cohere_results_cached(tmp_path):
    fc = FakeCohere()
    rr = make_cohere(fc, tmp_path)
    assert rr.rerank("q", HITS, 3) == rr.rerank("q", HITS, 3)
    assert fc.calls == 1


def test_cohere_cache_serves_a_larger_top_k(tmp_path):
    fc = FakeCohere()
    rr = make_cohere(fc, tmp_path)
    rr.rerank("q", HITS, 1)
    assert ids(rr.rerank("q", HITS, 50)) == ["c1", "c3", "c4", "c0", "c2"]
    assert fc.calls == 1


def test_cohere_cache_depends_on_query_and_ids(tmp_path):
    fc = FakeCohere()
    rr = make_cohere(fc, tmp_path)
    rr.rerank("q", HITS, 3)
    rr.rerank("other", HITS, 3)
    rr.rerank("q", HITS[:4], 3)
    assert fc.calls == 3


def test_cohere_cache_depends_on_texts(tmp_path):
    """Chunk ids come from positions, so re-chunking can change the text under an id."""
    fc = FakeCohere()
    rr = make_cohere(fc, tmp_path)
    rr.rerank("q", HITS, 3)
    changed = [make_hit(0, "x" * 9), *HITS[1:]]
    assert ids(changed) == ids(HITS)
    assert ids(rr.rerank("q", changed, 1)) == ["c0"]
    assert fc.calls == 2


def test_cohere_empty_hits_call_nothing(tmp_path):
    fc = FakeCohere()
    limiter = RateLimiter(1000, 60, daily_cap=0)
    assert make_cohere(fc, tmp_path, limiter).rerank("q", [], 3) == []
    assert fc.calls == 0


def test_cohere_retries_429_and_counts_every_attempt(tmp_path):
    fc = FakeCohere()
    fc.script = [too_many(), None]
    state = tmp_path / "ratelimit.json"
    limiter = RateLimiter(1000, 60, state_path=state, name="cohere")
    assert len(make_cohere(fc, tmp_path, limiter).rerank("q", HITS, 3)) == 3
    assert fc.calls == 2
    assert json.loads(state.read_text())["cohere"][date.today().isoformat()] == 2


def test_cohere_persistent_429_is_quota_exceeded(tmp_path):
    fc = FakeCohere()
    fc.script = [too_many() for _ in range(20)]
    with pytest.raises(RerankQuotaExceeded):
        make_cohere(fc, tmp_path).rerank("q", HITS, 3)
    assert fc.calls == 6


def test_cohere_daily_limit_is_quota_exceeded(tmp_path):
    fc = FakeCohere()
    limiter = RateLimiter(1000, 60, daily_cap=0)
    with pytest.raises(RerankQuotaExceeded):
        make_cohere(fc, tmp_path, limiter).rerank("q", HITS, 3)
    assert fc.calls == 0


def test_cohere_monthly_limit_is_quota_exceeded_but_cache_still_serves(tmp_path):
    fc = FakeCohere()
    cached = make_cohere(fc, tmp_path).rerank("q", HITS, 3)
    assert fc.calls == 1
    capped = make_cohere(fc, tmp_path, RateLimiter(1000, 60, monthly_cap=1))
    capped.limiter.acquire()  # uses the month's only call
    assert capped.rerank("q", HITS, 3) == cached
    with pytest.raises(RerankQuotaExceeded, match="monthly quota"):
        capped.rerank("other", HITS, 3)
    assert fc.calls == 1


def test_cohere_bad_key_propagates_without_retry(tmp_path):
    fc = FakeCohere()
    fc.script = [UnauthorizedError(body={"message": "invalid api token"})]
    with pytest.raises(UnauthorizedError):
        make_cohere(fc, tmp_path).rerank("q", HITS, 3)
    assert fc.calls == 1


@pytest.mark.parametrize("failure", [503, "transport"])
def test_cohere_retries_server_and_transport_errors(tmp_path, failure):
    error: Exception = (
        httpx.ConnectError("down")
        if failure == "transport"
        else cohere.core.ApiError(status_code=503, body="unavailable")
    )
    fc = FakeCohere()
    fc.script = [error, None]
    make_cohere(fc, tmp_path).rerank("q", HITS, 3)
    assert fc.calls == 2


def test_cohere_sdk_does_not_retry_behind_the_limiter(tmp_path):
    """The real SDK client against a stub transport: one request per limiter slot."""
    requests: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(429, json={"message": "trial key limit"})

    client = cohere.ClientV2(
        api_key="test", httpx_client=httpx.Client(transport=httpx.MockTransport(handle))
    )
    state = tmp_path / "ratelimit.json"
    limiter = RateLimiter(1000, 60, state_path=state, name="cohere")
    with pytest.raises(RerankQuotaExceeded):
        make_cohere(client, tmp_path, limiter).rerank("q", HITS, 3)
    assert len(requests) == json.loads(state.read_text())["cohere"][date.today().isoformat()]


def test_cohere_from_settings_limits_per_minute_and_persists(tmp_path):
    s = Settings(_env_file=None, cohere_api_key="test", cohere_per_minute=7, data_dir=tmp_path)
    rr = CohereReranker.from_settings(s, DiskCache(tmp_path / "c.db"))
    assert rr.model == s.cohere_model
    assert (rr.limiter.max_calls, rr.limiter.period_s, rr.limiter.name) == (7, 60, "cohere")
    assert rr.limiter.state_path == tmp_path / "ratelimit.json"
    assert rr.limiter.monthly_cap == s.cohere_per_month == 1000


def test_cohere_from_settings_monthly_cap(tmp_path):
    s = Settings(_env_file=None, cohere_api_key="test", cohere_per_month=50, data_dir=tmp_path)
    rr = CohereReranker.from_settings(s, DiskCache(tmp_path / "c.db"))
    assert rr.limiter.monthly_cap == 50


def test_cohere_from_settings_without_key(tmp_path):
    s = Settings(_env_file=None, cohere_api_key=None, data_dir=tmp_path)
    with pytest.raises(ValueError, match="COHERE_API_KEY"):
        CohereReranker.from_settings(s, DiskCache(tmp_path / "c.db"))


class FakeCrossEncoder:
    loaded: ClassVar[list[tuple[str, str]]] = []  # (model name, cache dir)

    def __init__(self, model_name: str, cache_dir: str) -> None:
        self.loaded.append((model_name, cache_dir))

    def rerank(self, query: str, documents: Iterable[str]) -> Iterable[float]:
        return (float(len(d)) for d in documents)


@pytest.fixture
def cross_encoder(monkeypatch):
    monkeypatch.setattr(FakeCrossEncoder, "loaded", [])
    monkeypatch.setattr(rerank, "TextCrossEncoder", FakeCrossEncoder)
    return FakeCrossEncoder


def test_local_loads_lazily_and_once_into_the_model_dir(cross_encoder, tmp_path):
    rr = LocalReranker("some/model", tmp_path)
    assert rr.rerank("q", [], 3) == []
    assert cross_encoder.loaded == []
    rr.rerank("q", HITS, 3)
    rr.rerank("q", HITS, 3)
    assert cross_encoder.loaded == [("some/model", str(tmp_path))]


def test_local_sorts_by_score(cross_encoder, tmp_path):
    hits = LocalReranker("some/model", tmp_path).rerank("q", HITS, 3)
    assert ids(hits) == ["c1", "c3", "c4"]
    assert [h.score for h in hits] == [5.0, 4.0, 3.0]
    assert len(LocalReranker("some/model", tmp_path).rerank("q", HITS, 50)) == 5


def test_local_model_load_failure_raises_model_unavailable(monkeypatch, tmp_path):
    def broken(model_name: str, cache_dir: str) -> None:
        raise OSError("download failed")

    monkeypatch.setattr(rerank, "TextCrossEncoder", broken)
    with pytest.raises(ModelUnavailable, match="some/model"):
        LocalReranker("some/model", tmp_path).rerank("q", HITS, 3)


def test_no_rerank_keeps_the_first_top_k():
    assert rerank.NoRerank().rerank("q", HITS, 3) == HITS[:3]
    assert rerank.NoRerank().rerank("q", [], 3) == []
