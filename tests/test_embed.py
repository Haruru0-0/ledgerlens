import json
import logging
import math
import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastembed.common.utils import define_cache_dir
from google.genai import errors, types

from ledgerlens import embed, ratelimit
from ledgerlens.cache import DiskCache
from ledgerlens.config import Settings
from ledgerlens.embed import (
    Bm25Embedder,
    GeminiEmbedder,
    LocalEmbedder,
    ModelUnavailable,
    build_dense_embedder,
)
from ledgerlens.ratelimit import DailyQuotaExceeded, RateLimiter, TokenPacer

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
    pacer: TokenPacer | None = None,
) -> GeminiEmbedder:
    return GeminiEmbedder(
        client,
        "gemini-embedding-001",
        DIM,
        batch,
        DiskCache(tmp_path / "c.db"),
        limiter or RateLimiter(1000, 60),
        pacer or TokenPacer(1_000_000, 60),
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


class FakeTime:
    def __init__(self) -> None:
        self.now = 0.0

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


class TimedModels(FakeModels):
    """Records when each request was sent."""

    def __init__(self, time: FakeTime) -> None:
        super().__init__(DIM)
        self.time = time
        self.sent_at: list[float] = []

    def embed_content(
        self, *, model: str, contents: list[str], config: types.EmbedContentConfig
    ) -> types.EmbedContentResponse:
        self.sent_at.append(self.time.now)
        return super().embed_content(model=model, contents=contents, config=config)


def timed(
    tmp_path: Path, max_tokens: int, batch: int = 100, per_minute: int = 100
) -> tuple[GeminiEmbedder, TimedModels]:
    t = FakeTime()
    fc = FakeClient()
    fc.models = TimedModels(t)
    e = make_embedder(
        fc,
        tmp_path,
        batch=batch,
        limiter=RateLimiter(per_minute, 60, clock=t.clock, sleep=t.sleep),
        pacer=TokenPacer(max_tokens, 60, clock=t.clock, sleep=t.sleep),
        sleep=t.sleep,
    )
    return e, fc.models


def text_of(tokens: int, letter: str = "a") -> str:
    """A text estimated at `tokens` tokens (3 characters each)."""
    return letter * (3 * tokens)


@pytest.mark.parametrize(("text", "tokens"), [("a", 1), ("abc", 1), ("abcd", 2), ("a" * 2000, 667)])
def test_token_estimate_is_a_third_of_the_length_rounded_up(text: str, tokens: int) -> None:
    assert embed._estimate_tokens(text) == tokens


def test_batches_are_packed_up_to_three_quarters_of_the_token_budget(tmp_path: Path) -> None:
    e, models = timed(tmp_path, max_tokens=100)
    texts = [text_of(30, "a"), text_of(45, "b"), text_of(1, "c"), text_of(74, "d")]
    v = e.embed_documents(texts)
    assert [c.contents for c in models.calls] == [texts[:2], texts[2:]]
    assert v == [pytest.approx(unit(t)) for t in texts]


def test_batch_count_limit_applies_within_the_token_budget(tmp_path: Path) -> None:
    e, models = timed(tmp_path, max_tokens=100, batch=2)
    e.embed_documents(["a", "b", "c"])
    assert [c.contents for c in models.calls] == [["a", "b"], ["c"]]
    assert models.sent_at == [0.0, 0.0]


def test_a_text_over_the_budget_is_sent_alone(tmp_path: Path) -> None:
    e, models = timed(tmp_path, max_tokens=100)
    texts = ["a", text_of(150, "b"), "c"]
    e.embed_documents(texts)
    assert [c.contents for c in models.calls] == [[t] for t in texts]
    assert models.sent_at == [0.0, 60.0, 120.0]


def test_queries_are_only_limited_by_their_tokens(tmp_path: Path) -> None:
    e, models = timed(tmp_path, max_tokens=100)
    for i in range(5):
        e.embed_query(f"query {i}")  # 3 tokens each
    assert models.sent_at == [0.0] * 5


def test_retries_count_against_the_token_budget(tmp_path: Path) -> None:
    e, models = timed(tmp_path, max_tokens=100)
    models.script = [api_error(503)]
    e.embed_documents([text_of(60)])
    assert models.sent_at == [0.0, 60.0]


def test_a_batch_just_over_three_quarters_of_the_budget_is_split(tmp_path: Path) -> None:
    e, models = timed(tmp_path, max_tokens=100)
    texts = [text_of(38, "a"), text_of(38, "b")]
    e.embed_documents(texts)
    assert [c.contents for c in models.calls] == [[t] for t in texts]


def test_request_limit_holds_when_the_tokens_force_a_wait(tmp_path: Path) -> None:
    e, models = timed(tmp_path, max_tokens=100, batch=1, per_minute=2)
    e.embed_documents([text_of(n, c) for n, c in [(70, "a"), (70, "b"), (10, "c"), (10, "d")]])
    assert models.sent_at == [0.0, 60.0, 60.0, 120.0]


def token_429() -> errors.APIError:
    """A 429 for the tokens-per-minute quota, which is named only in the details."""
    quota = "EmbedContentTokensPerMinutePerProjectPerModel-FreeTier"
    return errors.APIError(
        429,
        {
            "error": {
                "code": 429,
                "message": "You exceeded your current quota",
                "status": "RESOURCE_EXHAUSTED",
                "details": [{"violations": [{"quotaId": quota}]}],
            }
        },
    )


def test_a_batch_over_the_token_quota_is_split_in_half(tmp_path: Path) -> None:
    fc = FakeClient()
    fc.models.script = [token_429() for _ in range(6)]
    texts = ["a", "bb", "ccc", "dddd", "eeeee"]
    v = make_embedder(fc, tmp_path).embed_documents(texts)
    assert [c.contents for c in fc.calls[6:]] == [texts[:2], texts[2:]]
    assert v == [pytest.approx(unit(t)) for t in texts]


def test_halves_are_split_again_if_needed(tmp_path: Path) -> None:
    fc = FakeClient()
    fc.models.script = [token_429() for _ in range(12)]
    texts = ["a", "bb", "ccc", "dddd"]
    v = make_embedder(fc, tmp_path).embed_documents(texts)
    assert [c.contents for c in fc.calls[12:]] == [["a"], ["bb"], ["ccc", "dddd"]]
    assert v == [pytest.approx(unit(t)) for t in texts]


def test_a_finished_half_stays_cached_when_the_other_fails(tmp_path: Path) -> None:
    fc = FakeClient()
    fc.models.script = [*(token_429() for _ in range(6)), None, api_error(400)]
    e = make_embedder(fc, tmp_path)
    with pytest.raises(errors.APIError):
        e.embed_documents(["a", "bb"])
    e.embed_documents(["a", "bb"])
    assert [c.contents for c in fc.calls[6:]] == [["a"], ["bb"], ["bb"]]


def test_a_single_text_over_the_token_quota_stops(tmp_path: Path) -> None:
    fc = FakeClient()
    fc.models.script = [token_429() for _ in range(6)]
    with pytest.raises(DailyQuotaExceeded):
        make_embedder(fc, tmp_path).embed_documents(["a"])
    assert len(fc.calls) == 6


def test_other_429s_do_not_split_the_batch(tmp_path: Path) -> None:
    fc = FakeClient()
    fc.models.script = [api_error(429) for _ in range(6)]
    with pytest.raises(DailyQuotaExceeded):
        make_embedder(fc, tmp_path).embed_documents(["a", "bb"])
    assert [c.contents for c in fc.calls] == [["a", "bb"]] * 6


def test_token_window_is_measured_from_when_the_request_is_sent(tmp_path: Path) -> None:
    e, models = timed(tmp_path, max_tokens=100, batch=1, per_minute=1)
    e.embed_documents([text_of(10, "a"), text_of(60, "b")])
    e.limiter.max_calls = 100
    e.embed_documents([text_of(60, "c")])
    assert models.sent_at == [0.0, 60.0, 120.0]


def isolate_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the developer's `.env` and `EMBED_*` variables out of `Settings`."""
    monkeypatch.chdir(tmp_path)  # no .env here
    for name in list(os.environ):
        if name.upper().startswith("EMBED_"):
            monkeypatch.delenv(name)


def test_default_settings_pace_an_ingest_within_the_free_tier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    isolate_settings(tmp_path, monkeypatch)
    t = FakeTime()
    fc = FakeClient()
    fc.models = TimedModels(t)
    monkeypatch.setattr(embed.genai, "Client", lambda *, api_key: fc)
    settings = Settings(gemini_api_key="placeholder", data_dir=tmp_path, embed_dim=DIM)
    e = GeminiEmbedder.from_settings(settings, DiskCache(tmp_path / "c.db"))
    # Two seconds of slack: the server counts a request a little after it is sent.
    assert e.pacer.max_tokens == 30_000 and e.pacer.period_s == 62
    e.pacer = TokenPacer(e.pacer.max_tokens, e.pacer.period_s, clock=t.clock, sleep=t.sleep)
    e.embed_documents([f"{i:03}" + "a" * 1997 for i in range(100)])  # 667 tokens each
    assert [len(c.contents) for c in fc.calls] == [33, 33, 33, 1]
    assert fc.models.sent_at == [0.0, 62.0, 124.0, 124.0]
    # Headroom: even at 2.5 characters per token a request stays within the quota.
    assert max(sum(map(len, c.contents)) for c in fc.calls) / 2.5 < 30_000


def test_surviving_429_logs_the_api_message_without_the_key(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    isolate_settings(tmp_path, monkeypatch)
    t = FakeTime()
    key = "placeholder-key-value"
    message = f"Quota exceeded: EmbedContentTokensPerMinute-FreeTier (key {key})"
    fc = FakeClient()
    fc.models.script = [
        errors.APIError(429, {"error": {"code": 429, "message": message, "status": "X"}})
        for _ in range(6)
    ]
    monkeypatch.setattr(embed.genai, "Client", lambda *, api_key: fc)
    settings = Settings(gemini_api_key=key, data_dir=tmp_path, embed_dim=DIM)
    e = GeminiEmbedder.from_settings(settings, DiskCache(tmp_path / "c.db"))
    e._sleep = t.sleep
    e.limiter = RateLimiter(100, 60, clock=t.clock, sleep=t.sleep)
    e.pacer = TokenPacer(30_000, 62, clock=t.clock, sleep=t.sleep)
    with caplog.at_level(logging.WARNING, logger="ledgerlens"), pytest.raises(DailyQuotaExceeded):
        e.embed_documents(["a"])
    assert "Quota exceeded: EmbedContentTokensPerMinute-FreeTier (key [redacted])" in caplog.text
    assert key not in caplog.text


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
    monkeypatch.setattr(embed, "pacific_today", lambda: date(2000, 1, 1))
    settings = Settings(
        gemini_api_key="placeholder",
        data_dir=tmp_path / "data",
        embed_model="some-model",
        embed_dim=DIM,
        embed_batch=1,
        embed_per_minute=50,
        embed_per_day=2,
        embed_tokens_per_minute=500,
    )
    e = GeminiEmbedder.from_settings(settings, DiskCache(tmp_path / "c.db"))
    with pytest.raises(DailyQuotaExceeded):
        e.embed_documents(["a", "bb", "ccc"])
    assert keys == ["placeholder"]
    assert fc.calls[0] == Call("some-model", ["a"], "RETRIEVAL_DOCUMENT", DIM)
    assert len(fc.calls) == 2
    assert e.limiter.max_calls == 50 and e.limiter.period_s == 60
    assert e.pacer.max_tokens == 500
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
    assert ratelimit.pacific_today(utc) == expected


def test_bm25_is_loaded_from_the_model_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    loaded: list[tuple[str, dict[str, Any]]] = []

    def load(name: str, **kwargs: Any) -> object:
        loaded.append((name, kwargs))
        return object()

    monkeypatch.setattr(embed, "SparseTextEmbedding", load)
    Bm25Embedder(tmp_path / "models")
    assert loaded == [("Qdrant/bm25", {"cache_dir": str(tmp_path / "models")})]


@pytest.fixture(scope="module")
def bm25() -> Bm25Embedder:
    # The real model, kept in fastembed's own cache (FASTEMBED_CACHE_PATH, or the temp
    # folder): a test must not write into DATA_DIR, nor fetch the files on every run.
    return Bm25Embedder(define_cache_dir())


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


BGE = "BAAI/bge-base-en-v1.5"
BGE_PREFIX = "Represent this sentence for searching relevant passages: "


class FakeLocalModel:
    """Stands in for fastembed's `TextEmbedding`: records what it is asked to embed."""

    def __init__(self, dim: int = DIM) -> None:
        self.dim = dim
        self.calls: list[tuple[str, list[str]]] = []
        self.fail_on_call: int | None = None

    def token_count(self, text: str) -> int:
        """One token a character, truncated at 10 as fastembed truncates at 512."""
        return min(len(text), 10)

    def passage_embed(self, texts: list[str], **kwargs: Any) -> Any:
        return self._embed("passage", list(texts))

    def query_embed(self, query: str, **kwargs: Any) -> Any:
        return self._embed("query", [query])

    def _embed(self, kind: str, texts: list[str]) -> Any:
        self.calls.append((kind, texts))
        if len(self.calls) == self.fail_on_call:
            raise KeyboardInterrupt
        return iter([np.array(unit(t), dtype=np.float32) for t in texts])


def local(tmp_path: Path, model: FakeLocalModel, name: str = BGE, batch: int = 16) -> LocalEmbedder:
    return LocalEmbedder(
        name, DIM, batch, DiskCache(tmp_path / "c.db"), tmp_path / "models", model=model
    )


def test_local_documents_are_embedded_without_a_prefix(tmp_path: Path) -> None:
    model = FakeLocalModel()
    v = local(tmp_path, model).embed_documents(["a", "bb"])
    assert model.calls == [("passage", ["a", "bb"])]
    assert v == [pytest.approx(unit(t)) for t in ["a", "bb"]]
    assert all(type(x) is float for x in v[0])


def test_local_bge_queries_get_the_instruction_of_the_model_card(tmp_path: Path) -> None:
    model = FakeLocalModel()
    v = local(tmp_path, model).embed_query("revenue")
    assert model.calls == [("query", [BGE_PREFIX + "revenue"])]
    assert v == pytest.approx(unit(BGE_PREFIX + "revenue"))


def test_local_queries_of_other_models_are_left_alone(tmp_path: Path) -> None:
    model = FakeLocalModel()
    local(tmp_path, model, name="some/other-model").embed_query("revenue")
    assert model.calls == [("query", ["revenue"])]


def test_local_vectors_are_cached_by_model_and_kind(tmp_path: Path) -> None:
    model = FakeLocalModel()
    e = local(tmp_path, model)
    first = e.embed_documents(["a"])
    assert e.embed_documents(["a"]) == first
    assert len(model.calls) == 1
    e.embed_query("a")
    e.embed_query("a")
    assert [kind for kind, _ in model.calls] == ["passage", "query"]
    local(tmp_path, model, name="some/other-model").embed_documents(["a"])
    assert len(model.calls) == 3


def test_local_batches_hold_texts_of_similar_length_once_each(tmp_path: Path) -> None:
    model = FakeLocalModel()
    texts = ["aaaa", "a", "aaa", "a", "aa"]
    v = local(tmp_path, model, batch=2).embed_documents(texts)
    assert model.calls == [("passage", ["a", "aa"]), ("passage", ["aaa", "aaaa"])]
    assert v == [pytest.approx(unit(t)) for t in texts]


def test_local_interrupted_run_resumes_after_the_finished_batches(tmp_path: Path) -> None:
    model = FakeLocalModel()
    model.fail_on_call = 2
    e = local(tmp_path, model, batch=2)
    with pytest.raises(KeyboardInterrupt):
        e.embed_documents(["a", "bb", "ccc"])
    e.embed_documents(["a", "bb", "ccc"])
    assert [texts for _, texts in model.calls] == [["a", "bb"], ["ccc"], ["ccc"]]


def test_local_wrong_dimension_is_an_error_and_not_cached(tmp_path: Path) -> None:
    model = FakeLocalModel(dim=DIM)
    e = local(tmp_path, model)
    e.dim = DIM + 1
    for _ in range(2):
        with pytest.raises(ValueError, match="EMBED_DIM"):
            e.embed_documents(["a"])
    assert len(model.calls) == 2


def test_local_model_is_loaded_on_first_use_into_the_model_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loaded: list[tuple[str, dict[str, Any]]] = []
    model = FakeLocalModel()

    def load(name: str, **kwargs: Any) -> FakeLocalModel:
        loaded.append((name, kwargs))
        return model

    monkeypatch.setattr(embed, "TextEmbedding", load)
    s = Settings(_env_file=None, data_dir=tmp_path, embed_dim=DIM, local_embed_threads=3)
    e = LocalEmbedder.from_settings(s, DiskCache(tmp_path / "c.db"))
    assert loaded == []
    e.embed_documents(["a"])
    e.embed_query("b")
    assert loaded == [(BGE, {"cache_dir": str(tmp_path / "models"), "threads": 3})]
    assert e.batch == s.local_embed_batch


def test_local_cached_vectors_need_no_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    v = local(tmp_path, FakeLocalModel()).embed_documents(["a"])

    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("the model must not be loaded")

    monkeypatch.setattr(embed, "TextEmbedding", forbidden)
    e = LocalEmbedder(BGE, DIM, 16, DiskCache(tmp_path / "c.db"), tmp_path / "models")
    assert e.embed_documents(["a"]) == v


def test_local_model_that_cannot_be_loaded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*args: Any, **kwargs: Any) -> None:
        raise ValueError("Could not load model from any source")

    monkeypatch.setattr(embed, "TextEmbedding", broken)
    e = LocalEmbedder(BGE, DIM, 16, DiskCache(tmp_path / "c.db"), tmp_path / "models")
    with pytest.raises(ModelUnavailable, match=BGE):
        e.embed_documents(["a"])


def test_build_dense_embedder_defaults_to_local_without_a_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    isolate_settings(tmp_path, monkeypatch)
    s = Settings(_env_file=None, gemini_api_key=None, data_dir=tmp_path)
    assert isinstance(build_dense_embedder(s, DiskCache(tmp_path / "c.db")), LocalEmbedder)


def test_build_dense_embedder_can_use_gemini(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    isolate_settings(tmp_path, monkeypatch)
    monkeypatch.setattr(embed.genai, "Client", lambda *, api_key: FakeClient())
    s = Settings(
        _env_file=None, embed_provider="gemini", gemini_api_key="placeholder", data_dir=tmp_path
    )
    assert isinstance(build_dense_embedder(s, DiskCache(tmp_path / "c.db")), GeminiEmbedder)


def test_local_text_fits_if_the_model_does_not_truncate_it(tmp_path: Path) -> None:
    e = local(tmp_path, FakeLocalModel())
    e.max_tokens = 10
    assert e.fits("a" * 9)
    # A count at the limit may be a truncated one.
    assert not e.fits("a" * 10) and not e.fits("a" * 50)


def test_local_token_limit_comes_from_the_settings(tmp_path: Path) -> None:
    s = Settings(_env_file=None, data_dir=tmp_path, local_embed_max_tokens=256)
    assert LocalEmbedder.from_settings(s, DiskCache(tmp_path / "c.db")).max_tokens == 256


def test_gemini_chunks_are_not_limited_by_tokens(tmp_path: Path) -> None:
    assert make_embedder(FakeClient(), tmp_path).fits is None
