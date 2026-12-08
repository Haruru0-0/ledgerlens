import logging
import shutil
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

import httpx
import pytest
from qdrant_client.http.exceptions import ResponseHandlingException

from ledgerlens.embed import SparseVec
from ledgerlens.ingest import IngestState, ingest_filings
from ledgerlens.models import Chunk, FilingRecord
from ledgerlens.ratelimit import DailyQuotaExceeded

FIXTURE = Path(__file__).parent / "fixtures" / "mini_10k.html"


class FakeStore:
    def __init__(self) -> None:
        self.points: dict[str, Chunk] = {}
        self.deleted: list[str] = []
        self.fail_upsert_for: set[str] = set()
        self.upsert_error: Exception | None = None
        self.count_errors: dict[str, Exception] = {}

    def upsert(
        self, chunks: list[Chunk], dense: list[list[float]], sparse: list[SparseVec]
    ) -> None:
        assert len(chunks) == len(dense) == len(sparse)
        if self.upsert_error is not None:
            raise self.upsert_error
        if chunks[0].accession in self.fail_upsert_for:
            raise RuntimeError("store is unavailable")
        self.points.update({c.id: c for c in chunks})

    def delete_accession(self, accession: str) -> None:
        self.deleted.append(accession)
        self.points = {i: c for i, c in self.points.items() if c.accession != accession}

    def count(self, accession: str | None = None) -> int:
        if accession in self.count_errors:
            raise self.count_errors[accession]
        return sum(accession in (None, c.accession) for c in self.points.values())


class FakeDense:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.raise_quota_after_calls: int | None = None

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        limit = self.raise_quota_after_calls
        if limit is not None and len(self.calls) >= limit:
            raise DailyQuotaExceeded("gemini")
        self.calls.append(texts)
        return [[1.0, 0.0] for _ in texts]


class FakeSparse:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed_documents(self, texts: list[str]) -> list[SparseVec]:
        self.calls.append(texts)
        return [([1], [1.0]) for _ in texts]


@dataclass
class Env:
    records: list[FilingRecord]
    store: FakeStore
    dense: FakeDense
    sparse: FakeSparse
    state: IngestState


def make_record(data_dir: Path, year: int, html: str | None = None) -> FilingRecord:
    """A manifest record whose HTML (the mini 10-K unless given) is saved in `data_dir`."""
    accession = f"0000000001-{year}-000001"
    html_path = f"raw/FAKE/{year}_{accession}.html"
    target = data_dir / html_path
    target.parent.mkdir(parents=True, exist_ok=True)
    if html is None:
        shutil.copy(FIXTURE, target)
    else:
        target.write_text(html, encoding="utf-8")
    return FilingRecord(
        ticker="FAKE",
        company="Fake Corp",
        cik="1",
        fiscal_year=year,
        period_end=date(year, 9, 30),
        accession=accession,
        url=f"https://example.com/{accession}",
        html_path=html_path,
    )


def make_env(data_dir: Path, records: list[FilingRecord]) -> Env:
    state = IngestState(data_dir / "state" / "ingest.db")
    return Env(records, FakeStore(), FakeDense(), FakeSparse(), state)


@pytest.fixture
def env(tmp_path: Path) -> Env:
    return make_env(tmp_path, [make_record(tmp_path, 2023)])


@pytest.fixture
def env_two_filings(tmp_path: Path) -> Env:
    return make_env(tmp_path, [make_record(tmp_path, 2023), make_record(tmp_path, 2024)])


def run(env: Env, data_dir: Path, collection: str = "c", force: bool = False):  # type: ignore[no-untyped-def]
    return ingest_filings(
        env.records, data_dir, env.store, env.dense, env.sparse, env.state, collection, force=force
    )


def test_state_remembers_done_filings_per_collection(tmp_path: Path) -> None:
    path = tmp_path / "sub" / "ingest.db"
    state = IngestState(path)
    assert not state.is_done("a", "c")
    state.mark_done("a", "c", 3)
    state.mark_done("a", "c", 4)  # again is harmless

    reopened = IngestState(path)
    assert reopened.is_done("a", "c")
    assert not reopened.is_done("a", "other")
    assert not reopened.is_done("b", "c")


def test_ingest_then_rerun_skips(tmp_path: Path, env: Env) -> None:
    r1 = run(env, tmp_path)
    r2 = run(env, tmp_path)
    assert r1.ingested == 1 and r1.chunks > 0 and r1.stopped_reason is None
    assert r2.ingested == 0 and r2.skipped == 1 and r2.chunks == 0
    assert env.store.count() == r1.chunks  # no duplicates
    assert len(env.dense.calls) == 1


def test_one_embed_call_per_filing(tmp_path: Path, env_two_filings: Env) -> None:
    env = env_two_filings
    report = run(env, tmp_path)
    assert len(env.dense.calls) == 2 and len(env.sparse.calls) == 2
    assert env.dense.calls == env.sparse.calls
    assert sum(map(len, env.dense.calls)) == report.chunks
    assert {c.item for c in env.store.points.values()} == {"1", "1A", "7"}


def test_state_returns_the_recorded_chunk_count(tmp_path: Path) -> None:
    state = IngestState(tmp_path / "state.db")
    assert state.recorded_chunks("a", "c") is None
    state.mark_done("a", "c", 3)
    assert state.recorded_chunks("a", "c") == 3
    assert state.recorded_chunks("a", "other") is None


@pytest.mark.parametrize("lost", ["all", "some"])
def test_filing_whose_chunks_are_gone_is_ingested_again(
    tmp_path: Path, env: Env, caplog: pytest.LogCaptureFixture, lost: str
) -> None:
    first = run(env, tmp_path)
    if lost == "all":
        env.store.points.clear()
    else:
        env.store.points.popitem()

    again = run(env, tmp_path)

    assert again.ingested == 1 and again.skipped == 0
    assert env.store.count() == first.chunks
    [warning] = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert env.records[0].accession in warning and f"of {first.chunks}" in warning
    assert run(env, tmp_path).skipped == 1


def test_a_failing_count_only_fails_that_filing(tmp_path: Path, env_two_filings: Env) -> None:
    env = env_two_filings
    run(env, tmp_path)
    env.store.count_errors[env.records[0].accession] = RuntimeError("bad filing")

    report = run(env, tmp_path)

    assert report.skipped == 1 and report.ingested == 0


def test_unreachable_store_ends_the_run(tmp_path: Path, env_two_filings: Env) -> None:
    env = env_two_filings
    error = ResponseHandlingException(httpx.ConnectError("refused"))
    env.store.upsert_error = error

    with pytest.raises(ResponseHandlingException):
        run(env, tmp_path)

    assert len(env.dense.calls) == 1  # no quota is spent on the filings after it
    assert not env.state.is_done(env.records[0].accession, "c")


def test_old_chunks_of_a_filing_are_replaced(tmp_path: Path, env: Env) -> None:
    accession = env.records[0].accession
    stale = Chunk("stale", accession, "FAKE", 2023, "1", "t", "u", "old", 0, 3, "fixed500")
    env.store.points["stale"] = stale
    report = run(env, tmp_path)
    assert "stale" not in env.store.points
    assert env.store.count(accession) == report.chunks


def test_another_collection_is_ingested_again(tmp_path: Path, env: Env) -> None:
    run(env, tmp_path, "c")
    assert run(env, tmp_path, "d").ingested == 1


def test_quota_stops_cleanly_and_resumes(tmp_path: Path, env_two_filings: Env) -> None:
    env = env_two_filings
    env.dense.raise_quota_after_calls = 1
    r1 = run(env, tmp_path)
    assert r1.ingested == 1
    assert r1.stopped_reason == (
        "A quota for gemini was reached (see any warning above). "
        "Already-embedded chunks are cached; re-run later to continue."
    )
    assert env.store.deleted == [env.records[0].accession]  # the second one is untouched
    env.dense.raise_quota_after_calls = None
    r2 = run(env, tmp_path)
    assert r2.ingested == 1 and r2.skipped == 1 and r2.stopped_reason is None


def test_quota_stops_the_loop(tmp_path: Path, env_two_filings: Env) -> None:
    env = env_two_filings
    env.dense.raise_quota_after_calls = 0
    report = run(env, tmp_path)
    assert report.ingested == 0 and report.skipped == 0 and report.stopped_reason
    assert env.sparse.calls == [] and env.store.deleted == []


@pytest.mark.parametrize("failure", ["missing file", "upsert"])
def test_a_failing_filing_is_logged_and_retried_later(
    tmp_path: Path, env_two_filings: Env, caplog: pytest.LogCaptureFixture, failure: str
) -> None:
    env = env_two_filings
    first = env.records[0]
    if failure == "missing file":
        env.records[0] = replace(first, html_path="raw/FAKE/nothing.html")
    else:
        env.store.fail_upsert_for.add(first.accession)

    report = run(env, tmp_path)

    assert report.ingested == 1 and report.stopped_reason is None
    assert report.chunks == env.store.count()
    assert not env.state.is_done(first.accession, "c")
    assert first.accession in caplog.text


def test_missing_main_items_are_warned_about(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    body = "The company makes widgets and sells them to customers around the world. " * 5
    record = make_record(tmp_path, 2023, f"<p>Item 1. Business</p><p>{body}</p>")
    env = make_env(tmp_path, [record])

    with caplog.at_level(logging.WARNING, logger="ledgerlens.ingest"):
        report = run(env, tmp_path)

    assert report.ingested == 1
    [warning] = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert record.accession in warning and "1A, 7" in warning


def test_complete_filing_has_no_warning(
    tmp_path: Path, env: Env, caplog: pytest.LogCaptureFixture
) -> None:
    run(env, tmp_path)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_filing_without_chunks_is_not_marked_done(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    record = make_record(tmp_path, 2023, "<p>Nothing that looks like a 10-K.</p>")
    env = make_env(tmp_path, [record])

    report = run(env, tmp_path)

    assert report.ingested == 0 and report.skipped == 0 and report.chunks == 0
    assert not env.state.is_done(record.accession, "c")
    assert env.dense.calls == [] and env.store.deleted == []
    assert "no chunks" in caplog.text and record.accession in caplog.text


def test_force_reingests_done_filings(tmp_path: Path, env_two_filings: Env) -> None:
    env = env_two_filings
    first = run(env, tmp_path)

    forced = run(env, tmp_path, force=True)

    assert forced.ingested == 2 and forced.skipped == 0
    assert env.store.count() == first.chunks  # no duplicates


def test_interrupted_force_run_is_finished_by_a_plain_run(
    tmp_path: Path, env_two_filings: Env
) -> None:
    env = env_two_filings
    run(env, tmp_path)
    env.dense.raise_quota_after_calls = len(env.dense.calls) + 1  # fails on the second filing
    forced = run(env, tmp_path, force=True)
    assert forced.ingested == 1 and forced.stopped_reason

    env.dense.raise_quota_after_calls = None
    plain = run(env, tmp_path)

    assert plain.ingested == 1 and plain.skipped == 1


def test_forget_is_per_collection(tmp_path: Path) -> None:
    state = IngestState(tmp_path / "state.db")
    state.mark_done("x", "a", 3)
    state.mark_done("x", "b", 3)

    state.forget("x", "a")
    state.forget("never", "a")  # forgetting an unknown filing is harmless

    assert not state.is_done("x", "a")
    assert state.is_done("x", "b")
