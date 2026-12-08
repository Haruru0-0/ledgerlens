"""CLI tests. Every external service is faked: no network and no Qdrant server."""

import json
import shutil
from collections.abc import Iterator
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any, ClassVar

import duckdb
import httpx
import pytest
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from typer.testing import CliRunner

from ledgerlens import cli
from ledgerlens.config import Settings, get_settings
from ledgerlens.embed import ModelUnavailable
from ledgerlens.ingest import IngestReport
from ledgerlens.models import Chunk, FilingRecord, Filters, SearchHit
from ledgerlens.ratelimit import DailyQuotaExceeded
from ledgerlens.rerank import RerankQuotaExceeded
from ledgerlens.sec.download import DownloadReport
from ledgerlens.store import CollectionMismatch

FIXTURES = Path(__file__).parent / "fixtures"
USER_AGENT = "Test Person test@example.com"
runner = CliRunner()


@pytest.fixture(autouse=True)
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Run in an empty directory with no settings from the environment or a real `.env`."""
    monkeypatch.chdir(tmp_path)
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    # Nothing listens here, so a test that missed a fake cannot touch a real server.
    monkeypatch.setenv("QDRANT_URL", "http://127.0.0.1:1")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def set_env(monkeypatch: pytest.MonkeyPatch, **values: str) -> None:
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()


def write_manifest(*filings: tuple[str, str, int]) -> list[FilingRecord]:
    """Write `data/raw/manifest.jsonl`, relative to the working directory."""
    raw = Path("data") / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    records = []
    for ticker, cik, year in filings:
        record = FilingRecord(
            ticker=ticker,
            company=ticker,
            cik=cik,
            fiscal_year=year,
            period_end=date(year, 9, 30),
            accession=f"{cik}-{year}",
            url=f"https://example.com/{cik}-{year}",
            html_path=f"raw/{ticker}_{year}.html",
        )
        shutil.copy(FIXTURES / "mini_10k.html", Path("data") / record.html_path)
        records.append(record)
    lines = [json.dumps(asdict(r) | {"period_end": r.period_end.isoformat()}) for r in records]
    (raw / "manifest.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return records


def test_download_without_user_agent_exits_2() -> None:
    result = runner.invoke(cli.app, ["download"])
    assert result.exit_code == 2 and "SEC_USER_AGENT" in result.output


def test_download_prints_counts_and_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    set_env(monkeypatch, SEC_USER_AGENT=USER_AGENT)
    seen: dict[str, Any] = {}

    def fake_source(user_agent: str, limiter: Any) -> str:
        seen["user_agent"] = user_agent
        seen["rate"] = (limiter.max_calls, limiter.period_s)
        return "source"

    def fake_download(companies: Any, years: range, data_dir: Path, source: str) -> DownloadReport:
        seen["scope"] = (len(companies), years, data_dir, source)
        return DownloadReport(missing=[("XOM", 2020), ("WMT", 2021)])

    monkeypatch.setattr(cli, "EdgarSource", fake_source)
    monkeypatch.setattr(cli, "download_filings", fake_download)

    result = runner.invoke(cli.app, ["download"])

    assert result.exit_code == 0, result.output
    assert seen == {
        "user_agent": USER_AGENT,
        "rate": (8, 1),
        "scope": (10, range(2020, 2025), Path("data"), "source"),
    }
    assert "Downloaded: 0" in result.output and "Missing: 2" in result.output
    assert "XOM FY2020" in result.output and "WMT FY2021" in result.output


def test_load_numbers_without_user_agent_exits_2() -> None:
    write_manifest(("AAPL", "320193", 2023))
    result = runner.invoke(cli.app, ["load-numbers"])
    assert result.exit_code == 2 and "SEC_USER_AGENT" in result.output


def test_load_numbers_with_empty_manifest(monkeypatch: pytest.MonkeyPatch) -> None:
    set_env(monkeypatch, SEC_USER_AGENT=USER_AGENT)
    result = runner.invoke(cli.app, ["load-numbers"])
    assert result.exit_code == 1 and "ledgerlens download" in result.output


def facts_for(tag: str, year: int, value: int) -> dict[str, Any]:
    entry = {
        "start": f"{year}-01-01",
        "end": f"{year}-12-31",
        "val": value,
        "form": "10-K",
        "filed": f"{year + 1}-02-01",
        "accn": f"a-{year}",
    }
    return {"facts": {"us-gaap": {tag: {"units": {"USD": [entry]}}}}}


def fake_fetch(
    monkeypatch: pytest.MonkeyPatch, by_cik: dict[str, dict[str, Any] | int]
) -> list[str]:
    """Fake `fetch_companyfacts`; an int in `by_cik` is the status of an HTTP error."""
    asked: list[str] = []

    def fetch(cik: str, user_agent: str, limiter: Any, cache: Any) -> dict[str, Any]:
        asked.append(cik)
        found = by_cik[cik]
        if isinstance(found, int):
            request = httpx.Request("GET", "https://data.sec.gov/")
            raise httpx.HTTPStatusError(
                f"status {found}", request=request, response=httpx.Response(found, request=request)
            )
        return found

    monkeypatch.setattr(cli, "fetch_companyfacts", fetch)
    return asked


def revenue_rows() -> list[tuple[Any, ...]]:
    with duckdb.connect("data/numbers.duckdb", read_only=True) as con:
        return con.execute(
            "SELECT ticker, fiscal_year, value FROM facts "
            "WHERE metric = 'revenue' AND value IS NOT NULL ORDER BY ticker, fiscal_year"
        ).fetchall()


def test_load_numbers_merges_the_ciks_of_a_ticker(monkeypatch: pytest.MonkeyPatch) -> None:
    set_env(monkeypatch, SEC_USER_AGENT=USER_AGENT)
    write_manifest(("XOM", "34088", 2022), ("XOM", "2115436", 2023), ("XOM", "2115436", 2024))
    asked = fake_fetch(
        monkeypatch,
        {"34088": facts_for("Revenues", 2022, 10), "2115436": facts_for("Revenues", 2023, 20)},
    )

    result = runner.invoke(cli.app, ["load-numbers"])

    assert result.exit_code == 0, result.output
    assert asked == ["34088", "2115436"]
    assert revenue_rows() == [("XOM", 2022, 10.0), ("XOM", 2023, 20.0)]
    with duckdb.connect("data/numbers.duckdb", read_only=True) as con:
        [(rows, nulls)] = con.execute(
            "SELECT count(*), count(*) FILTER (WHERE value IS NULL) FROM facts"
        ).fetchall()
    assert nulls == rows - 2
    assert f"XOM: {nulls} NULL" in result.output


def test_load_numbers_skips_a_cik_without_facts(monkeypatch: pytest.MonkeyPatch) -> None:
    set_env(monkeypatch, SEC_USER_AGENT=USER_AGENT)
    write_manifest(("XOM", "34088", 2022), ("XOM", "2115436", 2023))
    fake_fetch(monkeypatch, {"34088": facts_for("Revenues", 2022, 10), "2115436": 404})

    result = runner.invoke(cli.app, ["load-numbers"])

    assert result.exit_code == 0, result.output
    assert revenue_rows() == [("XOM", 2022, 10.0)]


@pytest.mark.parametrize("status", [403, 404])
def test_load_numbers_fails_without_writing(monkeypatch: pytest.MonkeyPatch, status: int) -> None:
    set_env(monkeypatch, SEC_USER_AGENT=USER_AGENT)
    write_manifest(("AAPL", "320193", 2023))
    fake_fetch(monkeypatch, {"320193": status})

    result = runner.invoke(cli.app, ["load-numbers"])

    assert result.exit_code == 1 and "AAPL" in result.output
    assert isinstance(result.exception, SystemExit)
    assert not Path("data/numbers.duckdb").exists()


class FakeQdrantStore:
    instances: ClassVar[list["FakeQdrantStore"]] = []
    # Shared by the instances, like a server: chunks per (collection, accession).
    server: ClassVar[dict[tuple[str, str], int]] = {}
    errors: ClassVar[dict[str, Exception]] = {}  # method name -> what it raises

    def __init__(self, client: Any, collection: str, dim: int) -> None:
        self.collection = collection
        self.dim = dim
        self.log: list[str] = []
        self.instances.append(self)

    def _call(self, method: str) -> None:
        if method in self.errors:
            raise self.errors[method]

    def ensure_collection(self) -> None:
        self._call("ensure_collection")
        self.log.append("ensure")

    def count(self, accession: str) -> int:
        self._call("count")
        return self.server.get((self.collection, accession), 0)

    def delete_accession(self, accession: str) -> None:
        self.log.append("delete")
        self.server.pop((self.collection, accession), None)

    def upsert(self, chunks: list[Chunk], dense: Any, sparse: Any) -> None:
        self._call("upsert")
        self.log.append("upsert")
        self.server[(self.collection, chunks[0].accession)] = len(chunks)


class FakeEmbedder:
    quota = False
    fits: Any = None

    sparse_dirs: ClassVar[list[Path]] = []  # the model dirs given to the BM25 fake

    def __init__(self, model_dir: Path | None = None) -> None:
        if model_dir is not None:
            self.sparse_dirs.append(model_dir)

    @classmethod
    def from_settings(cls, s: Settings, cache: Any) -> "FakeEmbedder":
        return cls()

    def embed_documents(self, texts: list[str]) -> list[Any]:
        if self.quota:
            raise DailyQuotaExceeded("gemini")
        return [None for _ in texts]


@pytest.fixture
def services(monkeypatch: pytest.MonkeyPatch) -> list[FakeQdrantStore]:
    """Fake everything `ingest` talks to; returns the stores it creates."""
    FakeQdrantStore.instances = []
    monkeypatch.setattr(FakeQdrantStore, "server", {})
    monkeypatch.setattr(FakeQdrantStore, "errors", {})
    monkeypatch.setattr(FakeEmbedder, "quota", False)
    monkeypatch.setattr(FakeEmbedder, "sparse_dirs", [])
    monkeypatch.setattr(cli, "QdrantClient", lambda url: None)
    monkeypatch.setattr(cli, "QdrantStore", FakeQdrantStore)
    monkeypatch.setattr(cli, "build_dense_embedder", FakeEmbedder.from_settings)
    monkeypatch.setattr(cli, "Bm25Embedder", FakeEmbedder)
    return FakeQdrantStore.instances


@pytest.mark.parametrize("command", [["ingest"], ["search", "risks"]])
def test_missing_gemini_key_exits_2(monkeypatch: pytest.MonkeyPatch, command: list[str]) -> None:
    set_env(monkeypatch, EMBED_PROVIDER="gemini")
    write_manifest(("AAPL", "320193", 2023))
    result = runner.invoke(cli.app, command)
    assert result.exit_code == 2 and "GEMINI_API_KEY" in result.output


def test_ingest_with_empty_manifest(
    monkeypatch: pytest.MonkeyPatch, services: list[FakeQdrantStore]
) -> None:
    result = runner.invoke(cli.app, ["ingest"])
    assert result.exit_code == 1 and "ledgerlens download" in result.output
    assert services == []  # no collection is created for nothing


@pytest.mark.parametrize(
    ("args", "collection"),
    [([], "chunks_fixed500t_bge-base-en-v1.5"), (["--collection", "other"], "other")],
)
def test_ingest_prints_the_report(
    monkeypatch: pytest.MonkeyPatch,
    services: list[FakeQdrantStore],
    args: list[str],
    collection: str,
) -> None:
    set_env(monkeypatch, GEMINI_API_KEY="test-key")
    write_manifest(("AAPL", "320193", 2023))

    first = runner.invoke(cli.app, ["ingest", *args])
    second = runner.invoke(cli.app, ["ingest", *args])

    assert first.exit_code == 0, first.output
    assert "Ingested: 1" in first.output and "Skipped: 0" in first.output
    assert "Ingested: 0" in second.output and "Skipped: 1" in second.output
    assert services[0].collection == collection and services[0].dim == 768
    assert services[0].log == ["ensure", "delete", "upsert"]
    assert FakeEmbedder.sparse_dirs == [Path("data") / "models"] * 2
    assert Path("data/state.db").exists()


@pytest.mark.parametrize(("args", "force"), [([], False), (["--force"], True)])
def test_ingest_passes_force_on(
    monkeypatch: pytest.MonkeyPatch,
    services: list[FakeQdrantStore],
    args: list[str],
    force: bool,
) -> None:
    set_env(monkeypatch, GEMINI_API_KEY="test-key")
    write_manifest(("AAPL", "320193", 2023))
    seen: list[bool] = []

    def fake_ingest(*args: Any, force: bool = False, **kwargs: Any) -> IngestReport:
        seen.append(force)
        return IngestReport(ingested=1)

    monkeypatch.setattr(cli, "ingest_filings", fake_ingest)
    result = runner.invoke(cli.app, ["ingest", *args])

    assert result.exit_code == 0, result.output
    assert seen == [force]


def test_ingest_stopped_by_quota_exits_0(
    monkeypatch: pytest.MonkeyPatch, services: list[FakeQdrantStore]
) -> None:
    set_env(monkeypatch, GEMINI_API_KEY="test-key")
    write_manifest(("AAPL", "320193", 2023))
    monkeypatch.setattr(FakeEmbedder, "quota", True)

    result = runner.invoke(cli.app, ["ingest"])

    assert result.exit_code == 0, result.output
    assert "A quota for gemini was reached" in result.output


def unreachable() -> ResponseHandlingException:
    return ResponseHandlingException(httpx.ConnectError("connection refused"))


def http_error(status: int, reason: str) -> UnexpectedResponse:
    return UnexpectedResponse(status, reason, b"{}", httpx.Headers())


def assert_clean_failure(result: Any, *expected: str) -> None:
    assert result.exit_code == 1, result.output
    assert isinstance(result.exception, SystemExit)
    assert "Traceback" not in result.output
    for text in expected:
        assert text in result.output


def test_ingest_with_a_failed_filing_exits_1(
    monkeypatch: pytest.MonkeyPatch, services: list[FakeQdrantStore]
) -> None:
    set_env(monkeypatch, GEMINI_API_KEY="test-key")
    records = write_manifest(("AAPL", "320193", 2023), ("MSFT", "789019", 2023))
    (Path("data") / records[0].html_path).unlink()

    result = runner.invoke(cli.app, ["ingest"])

    assert result.exit_code == 1, result.output
    assert "Ingested: 1" in result.output and "Failed: 1" in result.output


@pytest.mark.parametrize("method", ["ensure_collection", "upsert"])
def test_ingest_with_unreachable_qdrant(
    monkeypatch: pytest.MonkeyPatch, services: list[FakeQdrantStore], method: str
) -> None:
    set_env(monkeypatch, GEMINI_API_KEY="test-key")
    write_manifest(("AAPL", "320193", 2023))
    FakeQdrantStore.errors[method] = unreachable()

    result = runner.invoke(cli.app, ["ingest", "--collection", "other"])

    assert_clean_failure(result, "Cannot reach Qdrant", "http://127.0.0.1:1", "'other'")


def test_ingest_rejected_by_qdrant(
    monkeypatch: pytest.MonkeyPatch, services: list[FakeQdrantStore]
) -> None:
    set_env(monkeypatch, GEMINI_API_KEY="test-key")
    write_manifest(("AAPL", "320193", 2023))
    FakeQdrantStore.errors["ensure_collection"] = http_error(401, "Unauthorized")

    result = runner.invoke(cli.app, ["ingest"])

    assert_clean_failure(
        result, "401 Unauthorized", "http://127.0.0.1:1", "'chunks_fixed500t_bge-base-en-v1.5'"
    )


def mismatch(collection: str) -> CollectionMismatch:
    return CollectionMismatch(f"Collection {collection!r} has dense vectors of size 4, not 768.")


def test_ingest_into_a_mismatched_collection_exits_1(
    monkeypatch: pytest.MonkeyPatch, services: list[FakeQdrantStore]
) -> None:
    set_env(monkeypatch, GEMINI_API_KEY="test-key")
    write_manifest(("AAPL", "320193", 2023))
    FakeQdrantStore.errors["ensure_collection"] = mismatch("other")

    result = runner.invoke(cli.app, ["ingest", "--collection", "other"])

    assert_clean_failure(result, "'other'", "EMBED_DIM")
    assert services[0].log == []  # nothing was written


class FakeRetriever:
    def __init__(self, hits: list[SearchHit], error: Exception | None = None) -> None:
        self.hits = hits
        self.error = error
        self.built: tuple[str, str, str | None] | None = None
        self.searched: tuple[str, Filters | None, int] | None = None

    def build(self, s: Settings, cache: Any, mode: str, rerank: str | None) -> "FakeRetriever":
        self.built = (s.collection, mode, rerank)
        return self

    def search(self, query: str, filters: Filters | None = None, k: int = 10) -> list[SearchHit]:
        self.searched = (query, filters, k)
        if self.error is not None:
            raise self.error
        return self.hits


def make_hit(text: str) -> SearchHit:
    chunk = Chunk(
        "id", "acc", "AAPL", 2024, "1A", "Risk Factors", "https://example.com/f", text, 0, 1, "s"
    )
    return SearchHit(chunk, 0.5)


def install(monkeypatch: pytest.MonkeyPatch, retriever: FakeRetriever) -> FakeRetriever:
    set_env(monkeypatch, GEMINI_API_KEY="test-key")
    monkeypatch.setattr(cli, "build_retriever", retriever.build)
    return retriever


def test_search_prints_hits(monkeypatch: pytest.MonkeyPatch) -> None:
    retriever = install(monkeypatch, FakeRetriever([make_hit("a" * 300 + "TAIL")]))

    result = runner.invoke(cli.app, ["search", "supply risk"])

    assert result.exit_code == 0, result.output
    assert "[0.5000] AAPL FY2024 Item 1A — Risk Factors" in result.output
    assert "a" * 300 in result.output and "TAIL" not in result.output
    assert "https://example.com/f" in result.output
    assert retriever.built == ("chunks_fixed500t_bge-base-en-v1.5", "hybrid", None)
    assert retriever.searched == ("supply risk", Filters(), 5)


def test_search_passes_options_on(monkeypatch: pytest.MonkeyPatch) -> None:
    retriever = install(monkeypatch, FakeRetriever([]))
    args = "search q --ticker aapl --ticker MSFT --year 2023 --year 2024 --item 1a --item 7"
    args += " -k 3 --mode dense --rerank local --collection other"

    result = runner.invoke(cli.app, args.split())

    assert result.exit_code == 0, result.output
    assert "No results" in result.output
    assert retriever.built == ("other", "dense", "local")
    assert retriever.searched == ("q", Filters(["AAPL", "MSFT"], [2023, 2024], ["1A", "7"]), 3)
    # The cached settings are unchanged.
    assert get_settings().collection == "chunks_fixed500t_bge-base-en-v1.5"


@pytest.mark.parametrize("args", [["--mode", "sparse"], ["--rerank", "best"], ["-k", "0"]])
def test_search_rejects_bad_options(monkeypatch: pytest.MonkeyPatch, args: list[str]) -> None:
    retriever = install(monkeypatch, FakeRetriever([]))
    result = runner.invoke(cli.app, ["search", "q", *args])
    assert result.exit_code == 2 and retriever.searched is None


@pytest.mark.parametrize(
    "error", [DailyQuotaExceeded("gemini"), RerankQuotaExceeded("Cohere trial limit reached")]
)
def test_search_out_of_quota_exits_without_traceback(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    install(monkeypatch, FakeRetriever([], error))
    result = runner.invoke(cli.app, ["search", "q"])
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert str(error) in result.output and "Traceback" not in result.output


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (unreachable(), "Cannot reach Qdrant"),
        (http_error(404, "Not Found"), "does not exist"),
        (http_error(500, "Internal Server Error"), "500 Internal Server Error"),
    ],
)
def test_search_with_qdrant_trouble(
    monkeypatch: pytest.MonkeyPatch, error: Exception, message: str
) -> None:
    install(monkeypatch, FakeRetriever([], error))
    result = runner.invoke(cli.app, ["search", "q", "--collection", "nope"])
    assert_clean_failure(result, message, "http://127.0.0.1:1", "'nope'")


def test_search_in_a_mismatched_collection_exits_1(monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch, FakeRetriever([], mismatch("nope")))
    result = runner.invoke(cli.app, ["search", "q", "--collection", "nope"])
    assert_clean_failure(result, "'nope'", "EMBED_DIM")


def test_search_with_cohere_but_no_key_exits_2(monkeypatch: pytest.MonkeyPatch) -> None:
    set_env(monkeypatch, GEMINI_API_KEY="test-key")
    result = runner.invoke(cli.app, ["search", "q", "--rerank", "cohere"])
    assert result.exit_code == 2 and "COHERE_API_KEY" in result.output


@pytest.mark.parametrize("charset", ["cp1252", "cp437", "ascii"])
def test_search_output_survives_a_narrow_console(
    monkeypatch: pytest.MonkeyPatch, charset: str
) -> None:
    install(monkeypatch, FakeRetriever([make_hit("Check ☒ box • dash — 中")]))
    result = CliRunner(charset=charset).invoke(cli.app, ["search", "q"])
    assert result.exit_code == 0, repr(result.exception)
    assert "https://example.com/f" in result.output


@pytest.mark.parametrize("command", [["ingest"], ["search", "risks"]])
def test_the_other_providers_collection_is_refused(
    services: list[FakeQdrantStore], command: list[str]
) -> None:
    write_manifest(("AAPL", "320193", 2023))
    result = runner.invoke(cli.app, [*command, "--collection", "chunks_fixed500"])
    assert result.exit_code == 2 and "other embedding provider" in result.output
    assert services == []


def test_bad_collection_setting_exits_2_without_traceback(monkeypatch: pytest.MonkeyPatch) -> None:
    set_env(monkeypatch, COLLECTION="chunks_fixed500")
    result = runner.invoke(cli.app, ["search", "q"])
    assert result.exit_code == 2 and "other embedding provider" in result.output
    assert isinstance(result.exception, SystemExit)


def test_ingest_without_the_local_model_stops_at_the_first_filing(
    monkeypatch: pytest.MonkeyPatch, services: list[FakeQdrantStore]
) -> None:
    write_manifest(("AAPL", "320193", 2023), ("MSFT", "789019", 2023))
    asked: list[int] = []

    def fail(self: FakeEmbedder, texts: list[str]) -> list[Any]:
        asked.append(len(texts))
        raise ModelUnavailable("Could not load the embedding model")

    monkeypatch.setattr(FakeEmbedder, "embed_documents", fail)
    result = runner.invoke(cli.app, ["ingest"])
    assert_clean_failure(result, "Could not load the embedding model")
    assert len(asked) == 1


def test_search_without_the_local_model(monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch, FakeRetriever([], ModelUnavailable("Could not load the embedding model")))
    result = runner.invoke(cli.app, ["search", "q"])
    assert_clean_failure(result, "Could not load the embedding model")


@pytest.mark.parametrize(("provider", "strategy"), [("local", "fixed500t"), ("gemini", "fixed500")])
def test_ingest_chunks_for_the_embedding_model(
    monkeypatch: pytest.MonkeyPatch,
    services: list[FakeQdrantStore],
    provider: str,
    strategy: str,
) -> None:
    set_env(monkeypatch, EMBED_PROVIDER=provider, GEMINI_API_KEY="test-key")
    write_manifest(("AAPL", "320193", 2023))
    monkeypatch.setattr(FakeEmbedder, "fits", lambda self, text: len(text) <= 100)
    stored: list[Chunk] = []

    def upsert(self: FakeQdrantStore, chunks: list[Chunk], dense: Any, sparse: Any) -> None:
        stored.extend(chunks)

    monkeypatch.setattr(FakeQdrantStore, "upsert", upsert)
    result = runner.invoke(cli.app, ["ingest"])

    assert result.exit_code == 0, result.output
    assert stored and {c.strategy for c in stored} == {strategy}
    assert max(len(c.text) for c in stored) <= 100


def test_a_zero_rate_setting_exits_2_without_traceback(monkeypatch: pytest.MonkeyPatch) -> None:
    set_env(monkeypatch, SEC_USER_AGENT=USER_AGENT, SEC_PER_SECOND="0")
    result = runner.invoke(cli.app, ["download"])
    assert result.exit_code == 2, result.output
    assert "Bad settings. SEC_PER_SECOND:" in result.output
    assert isinstance(result.exception, SystemExit)
