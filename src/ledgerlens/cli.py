"""The `ledgerlens` command line."""

import io
import logging
import sys
from functools import partial
from typing import Annotated, Any

import httpx
import typer
from qdrant_client import QdrantClient

from ledgerlens.agent.graph import NUMBERS_DB, AgentResult, StepRecord, build_agent
from ledgerlens.agent.llm import LLMError, ToolCall, ToolResult
from ledgerlens.cache import DiskCache
from ledgerlens.chunking import chunk_section
from ledgerlens.cli_common import cache as _cache
from ledgerlens.cli_common import fail as _fail
from ledgerlens.cli_common import qdrant_errors as _qdrant_errors
from ledgerlens.cli_common import quota_message as _quota_message
from ledgerlens.cli_common import require_embed_key as _require_embed_key
from ledgerlens.cli_common import require_manifest as _require_manifest
from ledgerlens.cli_common import settings as _settings
from ledgerlens.config import Company, Settings, load_companies, load_metric_map
from ledgerlens.embed import Bm25Embedder, ModelUnavailable, build_dense_embedder
from ledgerlens.evaluation.cli import agent_run, eval_retrieval, questions_app
from ledgerlens.ingest import IngestState, ingest_filings
from ledgerlens.models import Filters, SearchHit
from ledgerlens.numbers.facts import (
    extract_facts,
    fetch_companyfacts,
    load_facts_duckdb,
    merge_companyfacts,
)
from ledgerlens.ratelimit import DailyQuotaExceeded, RateLimiter
from ledgerlens.rerank import RerankQuotaExceeded
from ledgerlens.retrieve import RerankMode, SearchMode, build_retriever
from ledgerlens.sec.download import EdgarSource, download_filings
from ledgerlens.store import QdrantStore

_SNIPPET_CHARS = 300
_CALL_CHARS = 120

app = typer.Typer(
    help="Agentic RAG over SEC 10-K filings.",
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,  # a local holds Settings, and so the API keys
)
app.add_typer(questions_app, name="questions")
app.command("eval-retrieval")(eval_retrieval)
app.command("agent-run")(agent_run)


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


@app.command()
def ask(
    question: str,
    show_steps: Annotated[
        bool, typer.Option("--show-steps", help="Also show each step and the removed claims.")
    ] = False,
    as_json: Annotated[
        bool, typer.Option("--json", help="Print the whole result as JSON, nothing else.")
    ] = False,
    collection: Annotated[str | None, typer.Option(help="Qdrant collection to search.")] = None,
) -> None:
    """Answer a question about the filings, with checked claims and sources."""
    if not question.strip():
        _fail("Give a question to ask.", 2)
    s = _settings(collection)
    if not s.gemini_api_key:
        _fail(
            "GEMINI_API_KEY is not set. Add it to .env (a free key comes from Google AI Studio).",
            2,
        )
    if not (s.data_dir / NUMBERS_DB).is_file():
        _fail("No numbers database. Run `ledgerlens load-numbers` first.", 1)
    try:
        with _qdrant_errors(s):
            agent = build_agent(s, _cache(s), rerank_fallback=True)
            result = agent.ask(question)
    except typer.Exit:
        raise
    except DailyQuotaExceeded as e:
        _fail(_quota_message(s, e), 1)
    except (LLMError, ModelUnavailable, RerankQuotaExceeded) as e:
        _fail(str(e), 1)
    except httpx.HTTPError:
        # The text of a network error can hold the request URL, so it is not shown.
        _fail("Could not reach the network. Check your connection and try again.", 1)
    except Exception as e:  # noqa: BLE001
        # Never show the text: it can hold a key, a URL or a local path.
        logging.getLogger(__name__).error("ask failed: %s", type(e).__name__)
        _fail("Something went wrong while answering. Try again; if it repeats, check the log.", 1)
    if as_json:
        typer.echo(result.model_dump_json(indent=2))
        return
    typer.echo(result.answer)
    typer.echo()
    typer.echo(
        f"Status: {result.status} · steps {len(result.steps)} · LLM calls {result.llm_calls} "
        f"({result.cached_calls} cached) · {result.seconds:.1f} s"
    )
    if show_steps:
        _print_steps(result)


def _print_steps(result: AgentResult) -> None:
    for record in result.steps:
        typer.echo()
        typer.echo(f"Step {record.step}")
        for call in record.calls:
            typer.echo("  " + _shorten(f"{call.name} {_args_text(call)}"))
        for line in _result_lines(record):
            typer.echo("    " + line)
    if result.removed:
        typer.echo()
        typer.echo("Removed claims")
        for claim in result.removed:
            typer.echo(f"  - {claim.text} ({claim.problem or 'not supported'})")


def _args_text(call: ToolCall) -> str:
    return ", ".join(f"{k}={v}" for k, v in call.args.items())


def _shorten(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= _CALL_CHARS else text[: _CALL_CHARS - 1] + "…"


def _result_lines(record: StepRecord) -> list[str]:
    return [_result_line(r) for r in record.results]


def _result_line(result: ToolResult) -> str:
    c = result.content
    if "error" in c:
        return _shorten(f"error: {c['error']}")
    if isinstance(c.get("results"), list):
        ids = [str(r.get("id")) for r in c["results"] if isinstance(r, dict)]
        if not ids:
            return "no results"
        return ids[0] if len(ids) == 1 else f"{ids[0]}-{ids[-1]}"
    if "rows" in c:
        n = len(c["rows"])
        return f"{c.get('id', 'Q')}: {n} row{'' if n == 1 else 's'}"
    if "value" in c:
        return _shorten(f"{c.get('id', 'K')}: {c['value']}")
    return "ok"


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


def _sec_limiter(s: Settings) -> RateLimiter:
    return RateLimiter(s.sec_per_second, 1, name="sec")


def _require_user_agent(s: Settings) -> str:
    if not s.sec_user_agent:
        _fail("SEC_USER_AGENT is not set. Add your name and email to .env; SEC requires it.", 2)
    return s.sec_user_agent
