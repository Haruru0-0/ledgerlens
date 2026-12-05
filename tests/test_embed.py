import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest
from google.genai import errors, types

from ledgerlens import embed
from ledgerlens.cache import DiskCache
from ledgerlens.config import Settings
from ledgerlens.embed import Bm25Embedder, GeminiEmbedder
from ledgerlens.ratelimit import DailyQuotaExceeded, RateLimiter

DIM = 4


@dataclass
class Call:
    model: str
    contents: list[str]
    task_type: str | None
    dim: int | None


class FakeModels:
    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.calls: list[Call] = []
        # One entry is consumed per request; an exception is raised, None succeeds.
        self.script: list[Exception | None] = []

    def embed_content(
        self, *, model: str, contents: list[str], config: types.EmbedContentConfig
    ) -> types.EmbedContentResponse:
        self.calls.append(
            Call(model, list(contents), config.task_type, config.output_dimensionality)
        )
        error = self.script.pop(0) if self.script else None
        if error is not None:
            raise error
        return types.EmbedContentResponse(
            embeddings=[
                types.ContentEmbedding(values=[float(len(t)), 1.0] + [0.0] * (self.dim - 2))
                for t in contents
            ]
        )


class FakeClient:
    def __init__(self, dim: int = DIM) -> None:
        self.models = FakeModels(dim)

    @property
    def calls(self) -> list[Call]:
        return self.models.calls


def make_embedder(
    client: Any,
    tmp_path: Path,
    batch: int = 100,
    limiter: RateLimiter | None = None,
    sleep: Callable[[float], None] = lambda s: None,
) -> GeminiEmbedder:
    return GeminiEmbedder(
        client,
        "gemini-embedding-001",
        DIM,
        batch,
        DiskCache(tmp_path / "c.db"),
        limiter or RateLimiter(1000, 60),
        sleep=sleep,
    )


def api_error(code: int) -> errors.APIError:
    return errors.APIError(code, {"error": {"code": code, "message": "boom", "status": "X"}})


def unit(text: str) -> list[float]:
    """The normalised vector the fake client's output should become."""
    norm = math.hypot(len(text), 1.0)
    return [len(text) / norm, 1.0 / norm] + [0.0] * (DIM - 2)


def test_batches_and_caches(tmp_path: Path) -> None:
    fc = FakeClient()
    e = make_embedder(fc, tmp_path, batch=2)
    v = e.embed_documents(["a", "bb", "ccc"])
    assert len(v) == 3 and len(fc.calls) == 2  # 2 + 1
    assert e.embed_documents(["a", "bb", "ccc"]) == v
    assert len(fc.calls) == 2  # all cached


def test_only_uncached_texts_are_sent(tmp_path: Path) -> None:
    fc = FakeClient()
    e = make_embedder(fc, tmp_path)
    e.embed_documents(["a", "ccc"])
    v = e.embed_documents(["a", "bb", "ccc"])
    assert fc.calls[-1].contents == ["bb"]
    assert v == [pytest.approx(unit(t)) for t in ["a", "bb", "ccc"]]


def test_request_carries_model_and_dimension(tmp_path: Path) -> None:
    fc = FakeClient()
    make_embedder(fc, tmp_path).embed_documents(["a"])
    assert fc.calls == [Call("gemini-embedding-001", ["a"], "RETRIEVAL_DOCUMENT", DIM)]


def test_cache_is_separate_per_model(tmp_path: Path) -> None:
    fc = FakeClient()
    make_embedder(fc, tmp_path).embed_documents(["a"])
    other = make_embedder(fc, tmp_path)
    other.model = "another-model"
    other.embed_documents(["a"])
    assert len(fc.calls) == 2


def test_duplicate_texts_are_sent_once(tmp_path: Path) -> None:
    fc = FakeClient()
    v = make_embedder(fc, tmp_path, batch=2).embed_documents(["bb", "a", "bb", "a", "bb"])
    assert [c.contents for c in fc.calls] == [["bb", "a"]]
    assert v == [pytest.approx(unit(t)) for t in ["bb", "a", "bb", "a", "bb"]]


def test_no_texts_makes_no_calls(tmp_path: Path) -> None:
    fc = FakeClient()
    assert make_embedder(fc, tmp_path).embed_documents([]) == []
    assert fc.calls == []


def test_vectors_are_normalised(tmp_path: Path) -> None:
    v = make_embedder(FakeClient(), tmp_path).embed_query("hello")
    assert math.isclose(sum(x * x for x in v), 1.0, rel_tol=1e-6)


def test_query_and_document_use_different_task_types(tmp_path: Path) -> None:
    fc = FakeClient()
    e = make_embedder(fc, tmp_path)
    e.embed_query("x")
    e.embed_documents(["x"])
    assert [c.task_type for c in fc.calls] == ["RETRIEVAL_QUERY", "RETRIEVAL_DOCUMENT"]


@pytest.mark.parametrize("code", [429, 500, 503])
def test_retryable_errors_are_retried_and_each_attempt_is_counted(
    tmp_path: Path, code: int
) -> None:
    fc = FakeClient()
    fc.models.script = [api_error(code), api_error(code)]
    state = tmp_path / "rl.json"
    limiter = RateLimiter(1000, 60, state_path=state, name="gemini", today=lambda: date(2026, 1, 2))
    v = make_embedder(fc, tmp_path, limiter=limiter).embed_documents(["a"])
    assert v == [pytest.approx(unit("a"))]
    assert len(fc.calls) == 3
    assert json.loads(state.read_text(encoding="utf-8")) == {"gemini": {"2026-01-02": 3}}


def test_persistent_429_becomes_daily_quota_exceeded(tmp_path: Path) -> None:
    fc = FakeClient()
    last = api_error(429)
    fc.models.script = [api_error(429) for _ in range(5)] + [last]
    slept: list[float] = []
    e = make_embedder(fc, tmp_path, sleep=slept.append)
    with pytest.raises(DailyQuotaExceeded) as caught:
        e.embed_documents(["a"])
    assert caught.value.name == "gemini"
    assert caught.value.__cause__ is last
    assert len(fc.calls) == 6
    assert sum(slept) > 60  # outlasts a per-minute window


@pytest.mark.parametrize(("code", "attempts"), [(400, 1), (403, 1), (503, 6)])
def test_other_api_errors_propagate_unchanged(tmp_path: Path, code: int, attempts: int) -> None:
    fc = FakeClient()
    errs: list[Exception | None] = [api_error(code) for _ in range(attempts)]
    fc.models.script = list(errs)
    with pytest.raises(errors.APIError) as caught:
        make_embedder(fc, tmp_path).embed_documents(["a"])
    assert caught.value is errs[-1]
    assert len(fc.calls) == attempts


def test_non_api_errors_are_not_retried(tmp_path: Path) -> None:
    fc = FakeClient()
    boom = RuntimeError("boom")
    fc.models.script = [boom]
    with pytest.raises(RuntimeError) as caught:
        make_embedder(fc, tmp_path).embed_documents(["a"])
    assert caught.value is boom
    assert len(fc.calls) == 1


def test_finished_batches_stay_cached_when_a_later_one_fails(tmp_path: Path) -> None:
    fc = FakeClient()
    fc.models.script = [None, api_error(400)]
    e = make_embedder(fc, tmp_path, batch=2)
    with pytest.raises(errors.APIError):
        e.embed_documents(["a", "bb", "ccc"])
    e.embed_documents(["a", "bb", "ccc"])
    assert [c.contents for c in fc.calls] == [["a", "bb"], ["ccc"], ["ccc"]]


def test_local_daily_cap_stops_before_the_request(tmp_path: Path) -> None:
    fc = FakeClient()
    e = make_embedder(fc, tmp_path, batch=1, limiter=RateLimiter(1000, 60, daily_cap=1))
    with pytest.raises(DailyQuotaExceeded):
        e.embed_documents(["a", "bb"])
    assert [c.contents for c in fc.calls] == [["a"]]


def test_missing_vectors_in_response_are_an_error_and_not_cached(tmp_path: Path) -> None:
    class ShortModels(FakeModels):
        def embed_content(
            self, *, model: str, contents: list[str], config: types.EmbedContentConfig
        ) -> types.EmbedContentResponse:
            full = super().embed_content(model=model, contents=contents, config=config)
            assert full.embeddings is not None
            return types.EmbedContentResponse(embeddings=full.embeddings[:-1])

    fc = FakeClient()
    fc.models = ShortModels(DIM)
    e = make_embedder(fc, tmp_path)
    for _ in range(2):
        with pytest.raises(ValueError, match="1 embeddings for 2 texts"):
            e.embed_documents(["a", "bb"])
    assert len(fc.calls) == 2


def test_missing_key_message(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="GEMINI_API_KEY is not set"):
        GeminiEmbedder.from_settings(Settings(gemini_api_key=None), DiskCache(tmp_path / "c.db"))


def test_from_settings_uses_settings_and_persists_quota(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fc = FakeClient()
    keys: list[str] = []

    def client(*, api_key: str) -> FakeClient:
        keys.append(api_key)
        return fc

    monkeypatch.setattr(embed.genai, "Client", client)
    monkeypatch.setattr(embed, "_pacific_today", lambda: date(2000, 1, 1))
    settings = Settings(
        gemini_api_key="placeholder",
        data_dir=tmp_path / "data",
        embed_model="some-model",
        embed_dim=DIM,
        embed_batch=1,
        embed_per_minute=50,
        embed_per_day=2,
    )
    e = GeminiEmbedder.from_settings(settings, DiskCache(tmp_path / "c.db"))
    with pytest.raises(DailyQuotaExceeded):
        e.embed_documents(["a", "bb", "ccc"])
    assert keys == ["placeholder"]
    assert fc.calls[0] == Call("some-model", ["a"], "RETRIEVAL_DOCUMENT", DIM)
    assert len(fc.calls) == 2
    assert e.limiter.max_calls == 50 and e.limiter.period_s == 60
    state = tmp_path / "data" / "ratelimit.json"
    assert json.loads(state.read_text(encoding="utf-8")) == {"gemini": {"2000-01-01": 2}}


@pytest.mark.parametrize(
    ("utc", "expected"),
    [
        (datetime(2026, 12, 5, 7, 59, tzinfo=UTC), date(2026, 12, 4)),  # PST, UTC-8
        (datetime(2026, 12, 5, 8, 0, tzinfo=UTC), date(2026, 12, 5)),
        (datetime(2026, 7, 5, 6, 59, tzinfo=UTC), date(2026, 7, 4)),  # PDT, UTC-7
        (datetime(2026, 7, 5, 7, 0, tzinfo=UTC), date(2026, 7, 5)),
    ],
)
def test_quota_day_follows_pacific_time(utc: datetime, expected: date) -> None:
    assert embed._pacific_today(utc) == expected


@pytest.fixture(scope="module")
def bm25() -> Bm25Embedder:
    return Bm25Embedder()


# The first run downloads the model, and Hugging Face warns on Windows without symlinks.
_SYMLINK_WARNING = "ignore:`huggingface_hub` cache-system uses symlinks:UserWarning"


@pytest.mark.filterwarnings(_SYMLINK_WARNING)
def test_bm25_returns_sparse(bm25: Bm25Embedder) -> None:
    idx, vals = bm25.embed_query("revenue growth")
    assert len(idx) == len(vals) > 0
    assert all(type(i) is int for i in idx) and all(type(v) is float for v in vals)


@pytest.mark.filterwarnings(_SYMLINK_WARNING)
def test_bm25_documents_and_query_share_token_ids(bm25: Bm25Embedder) -> None:
    docs = bm25.embed_documents(["revenue revenue growth", "supply chain"])
    assert len(docs) == 2
    query_idx, query_vals = bm25.embed_query("revenue growth")
    doc_idx, doc_vals = docs[0]
    assert set(doc_idx) == set(query_idx)
    assert query_vals == [1.0, 1.0]
    assert len(set(doc_vals)) == 2  # term frequency weights the document side
    assert bm25.embed_documents([]) == []
