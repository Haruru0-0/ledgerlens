"""The `ledgerlens questions` commands: check, review and approve the test questions.

This module must not import `ledgerlens.cli`, which imports it to register the commands.
"""

from collections import Counter
from pathlib import Path
from typing import Annotated, NoReturn

import typer
from ragprobe.questions import Question, load_questions, save_questions

from ledgerlens.config import Settings, get_settings
from ledgerlens.evaluation.checks import check_questions, review_sheet
from ledgerlens.evaluation.corpus import Corpus
from ledgerlens.sec.download import read_manifest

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
    s = _settings()
    corpus = Corpus(read_manifest(s.data_dir), s.data_dir)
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
    s = _settings()
    corpus = Corpus(read_manifest(s.data_dir), s.data_dir)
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
        _fail(f"Unknown id(s): {', '.join(unknown)}. Nothing changed.", 1)
    wanted = set(ids)
    save_questions(
        questions,
        [q.model_copy(update={"reviewed": True}) if q.id in wanted else q for q in loaded],
    )
    typer.echo(f"Approved {len(wanted)} question(s).")


def _load(path: Path) -> list[Question]:
    if not path.exists():
        _fail(f"No question file at {path}.", 1)
    try:
        return load_questions(path)
    except ValueError as e:
        _fail(str(e), 1)


def _settings() -> Settings:
    try:
        return get_settings()
    except ValueError as e:  # pydantic's ValidationError included
        _fail(f"Bad settings. {e}", 2)


def _fail(message: str, code: int) -> NoReturn:
    typer.echo(message, err=True)
    raise typer.Exit(code)
