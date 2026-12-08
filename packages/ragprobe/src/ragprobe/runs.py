"""Retrieval runs: score a retriever on every `text` question, save it, compare two runs."""

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from ragprobe.evidence import SectionText, Span, resolve_evidence
from ragprobe.metrics import score
from ragprobe.questions import Question, questions_digest

Retrieve = Callable[[Question], list[Span]]
"""Returns the spans a system retrieved for a question, best first."""

_RUN_METRICS = {"recall@5": "recall@5", "recall@10": "recall@10", "mrr": "rr"}
"""Each run metric and the per-question score it is the mean of."""

_TOLERANCE = 1e-9


class QuestionResult(BaseModel):
    """One question's scores and every span the retriever returned, in rank order."""

    id: str
    scores: dict[str, float]
    retrieved: list[Span]


class RunResult(BaseModel):
    """One retrieval setup scored on a question set.

    `digest` is the `questions_digest` of the `text` questions that were run, so two
    runs can only be compared when they used the same questions and evidence.
    """

    name: str
    config: dict[str, Any]
    digest: str
    metrics: dict[str, float]
    questions: list[QuestionResult]


class Change(BaseModel):
    """One per-question score that moved between two runs."""

    id: str
    metric: str
    before: float
    after: float


class Comparison(BaseModel):
    """How a new run differs from a base run: metric deltas (new minus base) and moves."""

    deltas: dict[str, float]
    worse: list[Change]
    better: list[Change]


def run_retrieval(
    name: str,
    config: dict[str, Any],
    questions: list[Question],
    retrieve: Retrieve,
    section_text: SectionText,
) -> RunResult:
    """Score `retrieve` on every `text` question; other types are skipped.

    All gold evidence is resolved before the first `retrieve` call, so a missing quote
    raises `EvidenceNotFound` without spending any API quota. Errors from `retrieve`
    propagate. Raises `ValueError` if there are no `text` questions.
    """
    text_questions = [q for q in questions if q.type == "text"]
    if not text_questions:
        raise ValueError("no text questions to run")
    gold = resolve_evidence(text_questions, section_text)

    results: list[QuestionResult] = []
    for question in text_questions:
        retrieved = list(retrieve(question))
        results.append(
            QuestionResult(
                id=question.id, scores=score(retrieved, gold[question.id]), retrieved=retrieved
            )
        )
    metrics = {
        metric: sum(r.scores[key] for r in results) / len(results)
        for metric, key in _RUN_METRICS.items()
    }
    return RunResult(
        name=name,
        config=config,
        digest=questions_digest(text_questions),
        metrics=metrics,
        questions=results,
    )


def save_run(run: RunResult, path: Path) -> None:
    """Write `run` as JSON through a temporary file, so a crash never leaves half a file."""
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(run.model_dump_json(indent=2) + "\n")
    os.replace(tmp, path)


def load_run(path: Path) -> RunResult:
    """Read a run saved by `save_run`. Raises `ValueError` if the file is not a valid run."""
    return RunResult.model_validate_json(path.read_bytes())


def markdown_table(runs: list[RunResult]) -> str:
    """Return a Markdown table with one row per run, in the given order."""
    lines = [
        "| Setup | Questions | recall@5 | recall@10 | MRR |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for run in runs:
        name = run.name.replace("|", "\\|")
        m = run.metrics
        lines.append(
            f"| {name} | {len(run.questions)} | {m['recall@5']:.3f} "
            f"| {m['recall@10']:.3f} | {m['mrr']:.3f} |"
        )
    return "\n".join(lines) + "\n"


def compare(base: RunResult, new: RunResult) -> Comparison:
    """Compare `new` with `base`, which must have been run on the same questions.

    Raises `ValueError` if the digests differ. Changes smaller than 1e-9 are ignored.
    """
    if base.digest != new.digest:
        raise ValueError(
            f"runs used different questions (digest {base.digest[:12]} vs {new.digest[:12]})"
        )
    deltas = {
        metric: new.metrics[metric] - value
        for metric, value in base.metrics.items()
        if metric in new.metrics
    }
    new_scores = {q.id: q.scores for q in new.questions}
    worse: list[Change] = []
    better: list[Change] = []
    for question in base.questions:
        after_scores = new_scores.get(question.id, {})
        for metric, before in question.scores.items():
            if metric not in after_scores:
                continue
            after = after_scores[metric]
            change = Change(id=question.id, metric=metric, before=before, after=after)
            if after < before - _TOLERANCE:
                worse.append(change)
            elif after > before + _TOLERANCE:
                better.append(change)
    return Comparison(deltas=deltas, worse=worse, better=better)
