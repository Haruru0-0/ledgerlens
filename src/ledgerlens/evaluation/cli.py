"""The evaluation commands: `ledgerlens questions` (check, review and approve the test
questions) and `ledgerlens eval-retrieval`.

This module must not import `ledgerlens.cli`, which imports it to register the commands.
"""

import logging
from collections import Counter
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import httpx
import typer
from ragprobe.evidence import EvidenceNotFound
from ragprobe.questions import Question, load_questions, questions_digest, save_questions
from ragprobe.runs import RunResult, load_run, markdown_table, run_retrieval, save_run

from ledgerlens import cli_common
from ledgerlens.agent.graph import NUMBERS_DB, build_agent
from ledgerlens.agent.llm import LLMError
from ledgerlens.config import Settings
from ledgerlens.embed import ModelUnavailable
from ledgerlens.evaluation.agent_run import RunStopped, agent_config, run_agent, summary
from ledgerlens.evaluation.checks import check_questions, review_sheet
from ledgerlens.evaluation.corpus import Corpus, StaleIndex, retrieval_function
from ledgerlens.ratelimit import DailyQuotaExceeded
from ledgerlens.rerank import RerankQuotaExceeded
from ledgerlens.retrieve import RerankMode, SearchMode, build_retriever

QuestionsFile = Annotated[Path, typer.Option("--questions", help="The question file.")]
DEFAULT_QUESTIONS = Path("eval/questions.jsonl")
REVIEW_PATH = Path("eval/review.md")

questions_app = typer.Typer(
    help="Check, review and approve the test questions.", no_args_is_help=True
)


@questions_app.command()
def check(questions: QuestionsFile = DEFAULT_QUESTIONS) -> None:
    """Check every question against the filings and the numbers database."""
    loaded = _load(questions)
    s = cli_common.settings()
    corpus = Corpus(cli_common.require_manifest(s), s.data_dir)
    by_type = Counter(q.type for q in loaded)
    typer.echo(
        f"Questions: {len(loaded)} ("
        + ", ".join(f"{name}: {count}" for name, count in sorted(by_type.items()))
        + ")"
    )
    typer.echo(f"Dev: {sum(q.dev for q in loaded)}")
    typer.echo(f"Reviewed: {sum(q.reviewed for q in loaded)}")
    problems = check_questions(loaded, corpus, s.data_dir / "numbers.duckdb")
    if not problems:
        typer.echo("No problems.")
        return
    typer.echo(f"Problems: {len(problems)}")
    for problem in problems:
        typer.echo(f"  {problem}")
    raise typer.Exit(1)


@questions_app.command()
def review(questions: QuestionsFile = DEFAULT_QUESTIONS) -> None:
    """Write eval/review.md: the unreviewed questions with their evidence in context."""
    loaded = _load(questions)
    s = cli_common.settings()
    corpus = Corpus(cli_common.require_manifest(s), s.data_dir)
    REVIEW_PATH.parent.mkdir(parents=True, exist_ok=True)
    REVIEW_PATH.write_text(review_sheet(loaded, corpus), encoding="utf-8")
    todo = sum(not q.reviewed for q in loaded)
    typer.echo(f"Wrote {REVIEW_PATH}: {todo} question(s) to review.")


@questions_app.command()
def approve(
    ids: Annotated[list[str], typer.Argument(help="Ids of the questions to mark reviewed.")],
    questions: QuestionsFile = DEFAULT_QUESTIONS,
) -> None:
    """Mark questions as reviewed. Changes nothing if any id is unknown."""
    loaded = _load(questions)
    known = {q.id for q in loaded}
    unknown = [i for i in ids if i not in known]
    if unknown:
        cli_common.fail(f"Unknown id(s): {', '.join(unknown)}. Nothing changed.", 1)
    wanted = set(ids)
    save_questions(
        questions,
        [q.model_copy(update={"reviewed": True}) if q.id in wanted else q for q in loaded],
    )
    typer.echo(f"Approved {len(wanted)} question(s).")


class Setup(StrEnum):
    DENSE = "dense"
    HYBRID = "hybrid"
    HYBRID_COHERE = "hybrid-cohere"
    HYBRID_LOCAL = "hybrid-local"


# In run order. Never "auto": a run must use one reranker, not switch midway.
SETUPS: dict[Setup, tuple[SearchMode, RerankMode]] = {
    Setup.DENSE: ("dense", "none"),
    Setup.HYBRID: ("hybrid", "none"),
    Setup.HYBRID_COHERE: ("hybrid", "cohere"),
    Setup.HYBRID_LOCAL: ("hybrid", "local"),
}
K = 10
CANDIDATES = 30


def eval_retrieval(
    setup: Annotated[
        list[Setup] | None,
        typer.Option("--setup", help="A setup to run; may be repeated. All four if not given."),
    ] = None,
    dev: Annotated[bool, typer.Option("--dev", help="Only the dev questions.")] = False,
    no_filters: Annotated[
        bool, typer.Option("--no-filters", help="Search without ticker and year filters.")
    ] = False,
    include_unreviewed: Annotated[
        bool, typer.Option("--include-unreviewed", help="Also the questions not yet reviewed.")
    ] = False,
    collection: Annotated[str | None, typer.Option(help="Qdrant collection to search.")] = None,
    questions: QuestionsFile = DEFAULT_QUESTIONS,
    out: Annotated[Path, typer.Option(help="Folder for the result files.")] = Path("eval/results"),
) -> None:
    """Measure recall@5, recall@10 and MRR of each retrieval setup on the test questions."""
    loaded = _load(questions)
    chosen = [name for name in SETUPS if setup is None or name in setup]
    selected = [q for q in loaded if (include_unreviewed or q.reviewed) and (q.dev or not dev)]
    count = sum(q.type == "text" for q in selected)
    if count == 0:
        cli_common.fail("No approved text questions. Run `ledgerlens questions review`.", 1)
    s = cli_common.settings(collection)
    records = cli_common.require_manifest(s)
    cli_common.require_embed_key(s)
    if Setup.HYBRID_COHERE in chosen and not s.cohere_api_key:
        cli_common.fail(
            "COHERE_API_KEY is not set. Add it to .env, "
            "or leave out the hybrid-cohere setup with --setup.",
            2,
        )
    corpus = Corpus(records, s.data_dir)
    cache = cli_common.cache(s)
    suffix = "".join(
        part
        for part, used in (("-dev", dev), ("-nofilter", no_filters), ("-draft", include_unreviewed))
        if used
    )
    out.mkdir(parents=True, exist_ok=True)
    typer.echo(f"Questions: {count} text question(s); setups: {', '.join(chosen)}")

    stopped = False
    for name in chosen:
        mode, rerank = SETUPS[name]
        if rerank == "local":
            typer.echo("Note: the local reranker downloads about 1 GB the first time.")
        typer.echo(f"{name}: running...")
        retriever = build_retriever(s, cache, mode, rerank)
        retrieve = retrieval_function(
            retriever, corpus, use_filters=not no_filters, k=K, candidates=CANDIDATES
        )
        config = _config(s, mode, rerank, filters=not no_filters)
        try:
            with cli_common.qdrant_errors(s):
                run = run_retrieval(
                    f"{name}{suffix}", config, selected, retrieve, corpus.section_text
                )
        except (RerankQuotaExceeded, DailyQuotaExceeded, ModelUnavailable) as e:
            typer.echo(f"{name}: stopped, nothing written. {e}", err=True)
            typer.echo("re-run later: finished calls are cached", err=True)
            stopped = True
            continue
        except (StaleIndex, EvidenceNotFound) as e:
            cli_common.fail(str(e), 1)
        save_run(run, out / f"{name}{suffix}.json")
        m = run.metrics
        typer.echo(
            f"{name}: recall@5 {m['recall@5']:.3f}, recall@10 {m['recall@10']:.3f}, "
            f"MRR {m['mrr']:.3f}"
        )

    digest = questions_digest([q for q in selected if q.type == "text"])
    runs = _saved_runs(out, suffix, digest)
    if runs:
        table = markdown_table(runs)
        table_path = out / f"baseline{suffix}.md"
        table_path.write_text(table, encoding="utf-8")
        typer.echo()
        typer.echo(table, nl=False)
        typer.echo(f"Wrote {table_path}")
    if stopped:
        raise typer.Exit(1)


def agent_run(
    dev: Annotated[bool, typer.Option("--dev", help="Only the dev questions.")] = False,
    limit: Annotated[
        int | None, typer.Option("--limit", min=1, help="Only the first N questions.")
    ] = None,
    questions: QuestionsFile = DEFAULT_QUESTIONS,
    out: Annotated[Path | None, typer.Option(help="Result file (one line per question).")] = None,
) -> None:
    """Run the agent over the approved questions. Run again to continue after a stop."""
    loaded = _load(questions)
    selected = [q for q in loaded if q.reviewed and (q.dev or not dev)]
    if limit is not None:
        selected = selected[:limit]
    if not selected:
        cli_common.fail("No approved questions. Run `ledgerlens questions review`.", 1)
    if out is None:
        out = Path("eval/agent/dev.jsonl" if dev else "eval/agent/all.jsonl")
    s = cli_common.settings()
    if not s.gemini_api_key:
        cli_common.fail(
            "GEMINI_API_KEY is not set. Add it to .env (a free key comes from Google AI Studio).",
            2,
        )
    if not (s.data_dir / NUMBERS_DB).is_file():
        cli_common.fail("No numbers database. Run `ledgerlens load-numbers` first.", 1)
    typer.echo(f"Questions: {len(selected)}; results in {out}")
    try:
        with cli_common.qdrant_errors(s):
            # No reranker fallback: a run uses one reranker, so a used-up Cohere cap stops it.
            agent = build_agent(s, cli_common.cache(s), rerank_fallback=False)
            config = agent_config(s, agent.system)
            records = run_agent(selected, agent, s.agent_model, out, typer.echo, config=config)
    except typer.Exit:
        raise
    except RunStopped as e:
        if isinstance(e.cause, DailyQuotaExceeded):
            typer.echo(cli_common.quota_message(s, e.cause), err=True)
        else:
            typer.echo(str(e.cause), err=True)
        cli_common.fail(f"{e.done} of {e.total} done; run again after the reset.", 1)
    except DailyQuotaExceeded as e:
        cli_common.fail(cli_common.quota_message(s, e), 1)
    except (LLMError, ModelUnavailable, RerankQuotaExceeded) as e:
        cli_common.fail(str(e), 1)
    except httpx.HTTPError:
        # The text of a network error can hold the request URL, so it is not shown.
        cli_common.fail("Could not reach the network. Check your connection and try again.", 1)
    except Exception as e:  # noqa: BLE001
        # Never show the text: it can hold a key, a URL or a local path.
        logging.getLogger(__name__).error("agent-run failed: %s", type(e).__name__)
        cli_common.fail(
            "Something went wrong during the run. Run again to continue; "
            "if it repeats, check the log.",
            1,
        )
    typer.echo()
    typer.echo(summary(records))


def _config(s: Settings, mode: SearchMode, rerank: RerankMode, *, filters: bool) -> dict[str, Any]:
    reranker_model = {"cohere": s.cohere_model, "local": s.local_reranker_model}.get(rerank)
    embed_model = s.local_embed_model if s.embed_provider == "local" else s.embed_model
    return {
        "mode": mode,
        "rerank": rerank,
        "reranker_model": reranker_model,
        "embed_provider": s.embed_provider,
        "embed_model": embed_model,
        "collection": s.collection,
        "filters": filters,
        "k": K,
        "candidates": CANDIDATES,
    }


def _load(path: Path) -> list[Question]:
    if not path.exists():
        cli_common.fail(f"No question file at {path}.", 1)
    try:
        return load_questions(path)
    except ValueError as e:
        cli_common.fail(str(e), 1)


def _saved_runs(out: Path, suffix: str, digest: str) -> list[RunResult]:
    """The saved runs of every setup for these questions, in `SETUPS` order.

    So a re-run of one setup (say, after a quota stop) still gives the full table. A file
    that cannot be read, or was made from other questions, is left out with a note.
    """
    runs = []
    for name in SETUPS:
        path = out / f"{name}{suffix}.json"
        if not path.exists():
            continue
        try:
            run = load_run(path)
        except (OSError, ValueError) as e:
            typer.echo(f"Left out of the table: {path} cannot be read ({type(e).__name__}).")
            continue
        if run.digest != digest:
            typer.echo(f"Left out of the table: {path} was made from other questions.")
            continue
        runs.append(run)
    return runs
