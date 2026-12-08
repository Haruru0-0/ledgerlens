from pathlib import Path

import pytest
import ragprobe
from ragprobe.__main__ import main
from ragprobe.evidence import EvidenceNotFound, Span
from ragprobe.questions import Passage, Question, questions_digest
from ragprobe.runs import (
    Change,
    RunResult,
    compare,
    load_run,
    markdown_table,
    run_retrieval,
    save_run,
)

SALES = "Net sales increased eleven percent, driven by strong iPhone demand in Asia."
RESEARCH = "Research and development expenses rose to thirty billion dollars this year."
CORPUS = {
    ("D1", "S1"): SALES + " " + RESEARCH,
    ("D1", "S2"): "This other section talks about leases, office space and nothing else of use.",
}
SALES_SPAN = Span("D1", "S1", 0, len(SALES))
RESEARCH_SPAN = Span("D1", "S1", len(SALES) + 1, len(SALES) + 1 + len(RESEARCH))
JUNK_SPAN = Span("D1", "S2", 0, 60)


def section_text(doc_id: str, section: str) -> str | None:
    return CORPUS.get((doc_id, section))


def text_question(qid: str, quote: str) -> Question:
    return Question(
        id=qid,
        type="text",
        question=f"Question {qid}?",
        answer="an answer",
        evidence=[[Passage(doc_id="D1", section="S1", quote=quote)]],
    )


QUESTIONS = [
    text_question("q1", SALES),
    text_question("q2", RESEARCH),
    Question(id="u1", type="unanswerable", question="What will sales be in 2040?"),
]


class FakeRetriever:
    """Returns fixed spans per question id and records every call."""

    def __init__(self, answers: dict[str, list[Span]]) -> None:
        self.answers = answers
        self.calls: list[str] = []

    def __call__(self, question: Question) -> list[Span]:
        self.calls.append(question.id)
        return self.answers.get(question.id, [])


def make_run(name: str, answers: dict[str, list[Span]], questions: list[Question]) -> RunResult:
    return run_retrieval(name, {"k": 10}, questions, FakeRetriever(answers), section_text)


# --- run_retrieval --------------------------------------------------------------------


def test_run_retrieval_scores_each_text_question_and_takes_means() -> None:
    retriever = FakeRetriever({"q1": [JUNK_SPAN, SALES_SPAN], "q2": [JUNK_SPAN]})
    run = run_retrieval("dense", {"k": 10}, QUESTIONS, retriever, section_text)

    assert retriever.calls == ["q1", "q2"]  # the unanswerable question is skipped
    assert run.name == "dense"
    assert run.config == {"k": 10}
    assert run.digest == questions_digest(QUESTIONS[:2])
    assert [q.id for q in run.questions] == ["q1", "q2"]
    assert run.questions[0].scores == {"recall@5": 1.0, "recall@10": 1.0, "rr": 0.5}
    assert run.questions[1].scores == {"recall@5": 0.0, "recall@10": 0.0, "rr": 0.0}
    assert run.questions[0].retrieved == [JUNK_SPAN, SALES_SPAN]
    assert run.metrics == pytest.approx({"recall@5": 0.5, "recall@10": 0.5, "mrr": 0.25})
    assert set(run.metrics) == {"recall@5", "recall@10", "mrr"}


def test_run_retrieval_keeps_every_retrieved_span() -> None:
    many = [JUNK_SPAN] * 12 + [SALES_SPAN]
    run = make_run("dense", {"q1": many}, QUESTIONS[:1])
    assert run.questions[0].retrieved == many


def test_run_retrieval_without_text_questions_raises() -> None:
    retriever = FakeRetriever({})
    with pytest.raises(ValueError, match="text"):
        run_retrieval("dense", {}, QUESTIONS[2:], retriever, section_text)
    assert retriever.calls == []


def test_run_retrieval_checks_all_evidence_before_retrieving() -> None:
    bad = text_question("q3", "This sentence is nowhere in the corpus at all, not even close.")
    retriever = FakeRetriever({"q1": [SALES_SPAN]})
    with pytest.raises(EvidenceNotFound):
        run_retrieval("dense", {}, [*QUESTIONS, bad], retriever, section_text)
    assert retriever.calls == []


def test_run_retrieval_lets_retrieve_errors_propagate() -> None:
    def broken(question: Question) -> list[Span]:
        raise RuntimeError("rate limited")

    with pytest.raises(RuntimeError, match="rate limited"):
        run_retrieval("dense", {}, QUESTIONS, broken, section_text)


# --- save and load --------------------------------------------------------------------


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    run = make_run("dense", {"q1": [SALES_SPAN, JUNK_SPAN], "q2": [RESEARCH_SPAN]}, QUESTIONS)
    path = tmp_path / "run.json"
    save_run(run, path)

    loaded = load_run(path)
    assert loaded == run
    assert isinstance(loaded.questions[0].retrieved[0], Span)
    assert loaded.questions[0].retrieved == [SALES_SPAN, JUNK_SPAN]
    assert not (tmp_path / "run.json.tmp").exists()


def test_load_run_rejects_a_bad_file(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text('{"name": "x"}', encoding="utf-8")
    with pytest.raises(ValueError):
        load_run(path)


# --- markdown_table -------------------------------------------------------------------


def test_markdown_table_has_one_row_per_run_in_order() -> None:
    dense = make_run("dense", {"q1": [JUNK_SPAN, SALES_SPAN], "q2": [JUNK_SPAN]}, QUESTIONS)
    hybrid = make_run("hybrid", {"q1": [SALES_SPAN], "q2": [RESEARCH_SPAN]}, QUESTIONS)

    lines = markdown_table([dense, hybrid]).strip().splitlines()
    assert lines[0] == "| Setup | Questions | recall@5 | recall@10 | MRR |"
    assert lines[1].startswith("| ---")
    assert lines[2:] == [
        "| dense | 2 | 0.500 | 0.500 | 0.250 |",
        "| hybrid | 2 | 1.000 | 1.000 | 1.000 |",
    ]


# --- compare --------------------------------------------------------------------------


def test_compare_lists_a_question_that_got_worse() -> None:
    base = make_run("base", {"q1": [SALES_SPAN], "q2": [JUNK_SPAN]}, QUESTIONS)
    new = make_run("new", {"q1": [JUNK_SPAN, SALES_SPAN], "q2": [RESEARCH_SPAN]}, QUESTIONS)

    result = compare(base, new)
    assert result.worse == [Change(id="q1", metric="rr", before=1.0, after=0.5)]
    assert Change(id="q2", metric="rr", before=0.0, after=1.0) in result.better
    assert Change(id="q2", metric="recall@5", before=0.0, after=1.0) in result.better
    assert result.deltas == pytest.approx({"recall@5": 0.5, "recall@10": 0.5, "mrr": 0.25})


def test_compare_with_itself_has_no_changes() -> None:
    run = make_run("base", {"q1": [SALES_SPAN]}, QUESTIONS)
    result = compare(run, run)
    assert result.worse == []
    assert result.better == []
    assert result.deltas == {"recall@5": 0.0, "recall@10": 0.0, "mrr": 0.0}


def test_compare_refuses_runs_over_different_questions() -> None:
    base = make_run("base", {}, QUESTIONS)
    new = make_run("new", {}, QUESTIONS[:1])
    with pytest.raises(ValueError, match="digest"):
        compare(base, new)


# --- command line ---------------------------------------------------------------------


def saved_pair(tmp_path: Path, new_q1: list[Span]) -> tuple[str, str]:
    base = make_run("base", {"q1": [SALES_SPAN]}, QUESTIONS)
    new = make_run("new", {"q1": new_q1}, QUESTIONS)
    save_run(base, tmp_path / "base.json")
    save_run(new, tmp_path / "new.json")
    return str(tmp_path / "base.json"), str(tmp_path / "new.json")


def test_cli_exits_0_when_nothing_got_worse(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base, new = saved_pair(tmp_path, [SALES_SPAN])
    assert main(["compare", base, new]) == 0
    out = capsys.readouterr().out
    assert "mrr" in out
    assert "q1" not in out


def test_cli_exits_1_and_names_worse_questions(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base, new = saved_pair(tmp_path, [JUNK_SPAN, SALES_SPAN])
    assert main(["compare", base, new]) == 1
    out = capsys.readouterr().out
    assert "mrr: -0.250" in out
    assert "q1 rr: 1.000 -> 0.500" in out


def test_cli_counts_each_worse_question_once(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base, new = saved_pair(tmp_path, [JUNK_SPAN])
    assert main(["compare", base, new]) == 1
    out = capsys.readouterr().out
    assert "Questions that got worse (1):" in out
    assert "q1 recall@5: 1.000 -> 0.000" in out
    assert "q1 rr: 1.000 -> 0.000" in out


def test_cli_exits_2_on_a_missing_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base, _ = saved_pair(tmp_path, [SALES_SPAN])
    assert main(["compare", base, str(tmp_path / "missing.json")]) == 2
    err = capsys.readouterr().err
    assert len(err.strip().splitlines()) == 1


def test_cli_exits_2_on_different_digests(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base, _ = saved_pair(tmp_path, [SALES_SPAN])
    other = tmp_path / "other.json"
    save_run(make_run("other", {}, QUESTIONS[:1]), other)
    assert main(["compare", base, str(other)]) == 2
    err = capsys.readouterr().err
    assert "digest" in err
    assert len(err.strip().splitlines()) == 1


def test_public_names_are_exported() -> None:
    for name in (
        "Change",
        "Comparison",
        "QuestionResult",
        "Retrieve",
        "RunResult",
        "compare",
        "load_run",
        "markdown_table",
        "run_retrieval",
        "save_run",
    ):
        assert name in ragprobe.__all__
        assert hasattr(ragprobe, name)
