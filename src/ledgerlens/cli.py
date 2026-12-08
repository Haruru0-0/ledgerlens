"""The `ledgerlens` command line."""

import io
import logging
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial
from typing import Annotated, Any, NoReturn

import httpx
import typer
from pydantic import ValidationError
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from ledgerlens.cache import DiskCache
from ledgerlens.chunking import chunk_section
from ledgerlens.config import Company, Settings, get_settings, load_companies, load_metric_map
from ledgerlens.embed import Bm25Embedder, ModelUnavailable, build_dense_embedder
from ledgerlens.evaluation.cli import questions_app
from ledgerlens.ingest import IngestState, ingest_filings
from ledgerlens.models import FilingRecord, Filters, SearchHit
from ledgerlens.numbers.facts import (
    extract_facts,
    fetch_companyfacts,
    load_facts_duckdb,
    merge_companyfacts,
)
from ledgerlens.ratelimit import DailyQuotaExceeded, RateLimiter
from ledgerlens.rerank import RerankQuotaExceeded
from ledgerlens.retrieve import RerankMode, SearchMode, build_retriever
from ledgerlens.sec.download import EdgarSource, download_filings, read_manifest
from ledgerlens.store import CollectionMismatch, QdrantStore

_SNIPPET_CHARS = 300

app = typer.Typer(help="Agentic RAG over SEC 10-K filings.", no_args_is_help=True)
app.add_typer(questions_app, name="questions")


@app.callback()
def _setup() -> None:
    # Report text has characters that a Windows code page may lack: replace, don't crash.
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(errors="replace")
    logging.basicConfig(format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("ledgerlens").setLevel(logging.INFO)


@app.command()
def download() -> None:
    """Download the 10-K filings in scope from SEC EDGAR."""
    s = _settings()
    user_agent = _require_user_agent(s)
    companies, years = load_companies()
    source = EdgarSource(user_agent, _sec_limiter(s))
    report = download_filings(companies, years, s.data_dir, source)
    typer.echo(f"Downloaded: {len(report.downloaded)}")
    typer.echo(f"Already on disk: {len(report.skipped)}")
    typer.echo(f"Missing: {len(report.missing)}")
    for ticker, year in report.missing:
        typer.echo(f"  {ticker} FY{year}")


@app.command()
def load_numbers() -> None:
    """Load the key XBRL metrics of the downloaded companies into DuckDB."""
    s = _settings()
    user_agent = _require_user_agent(s)
    records = _require_manifest(s)
    companies, years = load_companies()
    metrics = load_metric_map()
    limiter = _sec_limiter(s)
    cache = _cache(s)
    rows = []
    summary = []
    for company in companies:
        # A company can have filed under a predecessor CIK in earlier years.
        ciks = list(dict.fromkeys(r.cik for r in records if r.ticker == company.ticker))
        if not ciks:
            summary.append(f"{company.ticker}: not loaded, no filing in the manifest")
            continue
        facts = _fetch_facts(company, ciks, user_agent, limiter, cache)
        company_rows = extract_facts(facts, company, metrics, years)
        rows.extend(company_rows)
        nulls = sum(row.value is None for row in company_rows)
        summary.append(f"{company.ticker}: {nulls} NULL of {len(company_rows)} metric values")
    db_path = s.data_dir / "numbers.duckdb"
    load_facts_duckdb(rows, metrics, db_path)
    typer.echo(f"Loaded {len(rows)} rows into {db_path}")
    for line in summary:
        typer.echo(line)


@app.command()
def ingest(
    collection: Annotated[str | None, typer.Option(help="Qdrant collection to fill.")] = None,
    force: Annotated[
        bool, typer.Option("--force", help="Ingest again the filings already ingested.")
    ] = False,
) -> None:
    """Chunk, embed and store the downloaded filings. Safe to run again."""
    s = _settings(collection)
    _require_embed_key(s)
    records = _require_manifest(s)
    dense = build_dense_embedder(s, _cache(s))
    sparse = Bm25Embedder(s.model_dir)
    store = QdrantStore(QdrantClient(url=s.qdrant_url), s.collection, s.embed_dim)
    state = IngestState(s.data_dir / "state.db")
    chunker = partial(chunk_section, strategy=s.chunk_strategy, fits=dense.fits)
    try:
        with _qdrant_errors(s):
            store.ensure_collection()
            report = ingest_filings(
                records, s.data_dir, store, dense, sparse, state, s.collection, chunker, force=force
            )
    except ModelUnavailable as e:
        _fail(str(e), 1)
    typer.echo(f"Collection: {s.collection}")
    typer.echo(f"Ingested: {report.ingested} filings ({report.chunks} chunks)")
    typer.echo(f"Skipped: {report.skipped} filings already ingested")
    failed = len(records) - report.ingested - report.skipped
    if report.stopped_reason:
        typer.echo(f"Not yet ingested: {failed} filings")
        typer.echo(report.stopped_reason)
    elif failed:
        _fail(f"Failed: {failed} filings (see the log above); run again to retry", 1)


@app.command()
def search(
    query: str,
    ticker: Annotated[list[str] | None, typer.Option(help="Only these tickers.")] = None,
    year: Annotated[list[int] | None, typer.Option(help="Only these fiscal years.")] = None,
    item: Annotated[list[str] | None, typer.Option(help="Only these 10-K items.")] = None,
    k: Annotated[int, typer.Option("-k", min=1, help="Number of results.")] = 5,
    mode: Annotated[SearchMode, typer.Option(help="Search mode.")] = "hybrid",
    rerank: Annotated[
        RerankMode | None, typer.Option(help="Reranker; the RERANKER setting if not given.")
    ] = None,
    collection: Annotated[str | None, typer.Option(help="Qdrant collection to search.")] = None,
) -> None:
    """Search the ingested filings."""
    s = _settings(collection)
    _require_embed_key(s)
    if (rerank or s.reranker) == "cohere" and not s.cohere_api_key:
        _fail("COHERE_API_KEY is not set. Add it to .env or choose another --rerank.", 2)
    filters = Filters(
        tickers=[t.upper() for t in ticker] if ticker else None,
        years=year or None,
        items=[i.upper() for i in item] if item else None,
    )
    retriever = build_retriever(s, _cache(s), mode, rerank)
    try:
        with _qdrant_errors(s):
            hits = retriever.search(query, filters, k=k)
    except (DailyQuotaExceeded, RerankQuotaExceeded, ModelUnavailable) as e:
        _fail(str(e), 1)
    if not hits:
        typer.echo("No results.")
    for hit in hits:
        _print_hit(hit)


def _print_hit(hit: SearchHit) -> None:
    c = hit.chunk
    typer.echo(f"[{hit.score:.4f}] {c.ticker} FY{c.fiscal_year} Item {c.item} — {c.title}")
    typer.echo(c.text[:_SNIPPET_CHARS])
    typer.echo(c.url)
    typer.echo()


def _fetch_facts(
    company: Company, ciks: list[str], user_agent: str, limiter: RateLimiter, cache: DiskCache
) -> dict[str, Any]:
    """Return the merged company facts of all `ciks`; exit if they cannot be had.

    One of several CIKs may have no facts at SEC (404).
    """
    found = []
    for cik in ciks:
        try:
            found.append(fetch_companyfacts(cik, user_agent, limiter, cache))
        except httpx.HTTPError as e:
            not_found = isinstance(e, httpx.HTTPStatusError) and e.response.status_code == 404
            if not (not_found and len(ciks) > 1):
                _fail(f"Could not fetch company facts of {company.ticker} (CIK {cik}): {e}", 1)
            typer.echo(f"{company.ticker}: SEC has no company facts for CIK {cik}", err=True)
    if not found:
        _fail(f"SEC has no company facts for any CIK of {company.ticker}.", 1)
    return merge_companyfacts(found)


@contextmanager
def _qdrant_errors(s: Settings) -> Iterator[None]:
    """Turn a failure to talk to Qdrant, or a wrong collection, into a message and exit code 1."""
    where = f"{s.qdrant_url} (collection {s.collection!r})"
    try:
        yield
    except CollectionMismatch as e:
        _fail(
            f"{e} EMBED_DIM is {s.embed_dim}. Check EMBED_DIM and --collection, "
            "or choose a new collection name.",
            1,
        )
    except ResponseHandlingException as e:
        _fail(f"Cannot reach Qdrant at {where}: {e.source}. Is it running?", 1)
    except UnexpectedResponse as e:
        if e.status_code == 404:
            _fail(
                f"Collection {s.collection!r} does not exist at Qdrant {s.qdrant_url}. "
                "Check --collection, or run `ledgerlens ingest` for it first.",
                1,
            )
        _fail(f"Qdrant at {where} answered {e.status_code} {e.reason_phrase}.", 1)


def _settings(collection: str | None = None) -> Settings:
    """The settings, with `collection` in place of the configured one if given."""
    try:
        s = get_settings()
        return s if collection is None else s.with_collection(collection)
    except ValidationError as e:
        problems = [
            ": ".join([*(str(part).upper() for part in err["loc"]), err["msg"]])
            for err in e.errors()
        ]
        _fail("Bad settings. " + "; ".join(problems), 2)
    except ValueError as e:
        _fail(str(e), 2)


def _cache(s: Settings) -> DiskCache:
    return DiskCache(s.data_dir / "cache.db")


def _sec_limiter(s: Settings) -> RateLimiter:
    return RateLimiter(s.sec_per_second, 1, name="sec")


def _require_user_agent(s: Settings) -> str:
    if not s.sec_user_agent:
        _fail("SEC_USER_AGENT is not set. Add your name and email to .env; SEC requires it.", 2)
    return s.sec_user_agent


def _require_embed_key(s: Settings) -> None:
    if s.embed_provider == "gemini" and not s.gemini_api_key:
        _fail("GEMINI_API_KEY is not set. Add it to .env.", 2)


def _require_manifest(s: Settings) -> list[FilingRecord]:
    records = read_manifest(s.data_dir)
    if not records:
        _fail(f"No filings in {s.data_dir}. Run `ledgerlens download` first.", 1)
    return records


def _fail(message: str, code: int) -> NoReturn:
    typer.echo(message, err=True)
    raise typer.Exit(code)
