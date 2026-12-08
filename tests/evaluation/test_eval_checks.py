"""Tests of the question checks, the review sheet and the `questions` commands. No network."""

import json
import shutil
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any

import duckdb
import pytest
from ragprobe.questions import Passage, Question, load_questions, save_questions
from typer.testing import CliRunner

from ledgerlens import cli
from ledgerlens.config import Settings, get_settings
from ledgerlens.evaluation.checks import check_questions, review_sheet
from ledgerlens.evaluation.corpus import Corpus
from ledgerlens.models import FilingRecord
from ledgerlens.numbers.facts import FactRow, load_facts_duckdb

FIXTURES = Path(__file__).parent.parent / "fixtures"
ACCESSION = "0001-23-000001"
URL = "https://example.com/acme-2023"
QUOTE = "The company's results can be affected by many factors, including global economic"
runner = CliRunner()


def make_data(data_dir: Path) -> list[FilingRecord]:
    """A data directory with one filing in its manifest and a numbers database."""
    raw = data_dir / "raw"
    raw.mkdir(parents=True)
    shutil.copy(FIXTURES / "mini_10k.html", raw / "acme_2023.html")
    record = FilingRecord(
        ticker="ACME",
        company="Acme Corp",
        cik="1",
        fiscal_year=2023,
        period_end=date(2023, 9, 30),
        accession=ACCESSION,
        url=URL,
        html_path="raw/acme_2023.html",
    )
    line = json.dumps(asdict(record) | {"period_end": record.period_end.isoformat()})
    (raw / "manifest.jsonl").write_text(line + "\n", encoding="utf-8")

    def fact(metric: str, value: float, note: str | None = None) -> FactRow:
        return FactRow(
            "ACME", "Acme Corp", 2023, date(2023, 9, 30), metric, value, "USD",
            ACCESSION, "Tag", note,
        )  # fmt: skip

    load_facts_duckdb(
        [fact("revenue", 100.0), fact("net_income", 10.0, note="restated")],
        [],
        data_dir / "numbers.duckdb",
    )
    return [record]


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    path = tmp_path / "data"
    make_data(path)
    return path


@pytest.fixture
def corpus(data_dir: Path) -> Corpus:
    from ledgerlens.sec.download import read_manifest

    return Corpus(read_manifest(data_dir), data_dir)


def text_q(id: str = "t1", quote: str = QUOTE, **metadata: Any) -> Question:
    meta = {"tickers": ["ACME"], "years": [2023]} | metadata
    return Question(
        id=id,
        type="text",
        question="What can affect the results?",
        answer="Economic conditions and more.",
        evidence=[[Passage(doc_id=ACCESSION, section="1A", quote=quote)]],
        metadata=meta,
    )


def numbers_q(
    sql: str = "SELECT value FROM facts WHERE metric = 'revenue'",
    expected: float | str = 100.0,
    id: str = "n1",
    **metadata: Any,
) -> Question:
    return Question(
        id=id, type="numbers", question="Revenue?", sql=sql, expected=expected, metadata=metadata
    )


def test_good_questions_have_no_problems(corpus: Corpus, data_dir: Path) -> None:
    db = data_dir / "numbers.duckdb"
    assert check_questions([text_q(), numbers_q()], corpus, db) == []


def test_missing_quote(corpus: Corpus, data_dir: Path) -> None:
    q = text_q(quote="This sentence does not appear anywhere in the filing at all, honestly.")
    problems = check_questions([q], corpus, data_dir / "numbers.duckdb")
    assert len(problems) == 1 and problems[0].startswith("t1: ")


def test_evidence_outside_question_years(corpus: Corpus, data_dir: Path) -> None:
    problems = check_questions([text_q(years=[2022])], corpus, data_dir / "numbers.duckdb")
    assert len(problems) == 1 and problems[0].startswith("t1: ")


def test_text_question_needs_tickers_and_years(corpus: Corpus, data_dir: Path) -> None:
    problems = check_questions([text_q(tickers=[])], corpus, data_dir / "numbers.duckdb")
    assert len(problems) == 1 and "tickers" in problems[0]


def test_wrong_expected(corpus: Corpus, data_dir: Path) -> None:
    problems = check_questions([numbers_q(expected=101.0)], corpus, data_dir / "numbers.duckdb")
    assert len(problems) == 1 and problems[0].startswith("n1: ")


def test_expected_within_tolerance(corpus: Corpus, data_dir: Path) -> None:
    q = numbers_q(expected=100.00001)
    assert check_questions([q], corpus, data_dir / "numbers.duckdb") == []


def test_delete_is_rejected_and_changes_nothing(corpus: Corpus, data_dir: Path) -> None:
    db = data_dir / "numbers.duckdb"
    problems = check_questions([numbers_q(sql="DELETE FROM facts")], corpus, db)
    assert len(problems) == 1 and problems[0].startswith("n1: ")
    with duckdb.connect(str(db), read_only=True) as con:
        assert con.execute("SELECT count(*) FROM facts").fetchone() == (2,)


def test_two_statements_are_rejected(corpus: Corpus, data_dir: Path) -> None:
    q = numbers_q(sql="SELECT 100.0; SELECT 100.0")
    problems = check_questions([q], corpus, data_dir / "numbers.duckdb")
    assert len(problems) == 1


def test_result_must_be_one_value(corpus: Corpus, data_dir: Path) -> None:
    q = numbers_q(sql="SELECT value FROM facts")
    problems = check_questions([q], corpus, data_dir / "numbers.duckdb")
    assert len(problems) == 1 and problems[0].startswith("n1: ")


def test_noted_figure_dependence(corpus: Corpus, data_dir: Path) -> None:
    db = data_dir / "numbers.duckdb"
    sql = "SELECT value FROM facts WHERE metric = 'net_income'"
    problems = check_questions([numbers_q(sql=sql, expected=10.0)], corpus, db)
    assert len(problems) == 1 and problems[0].startswith("n1: ")
    allowed = numbers_q(sql=sql, expected=10.0, allow_noted=True)
    assert check_questions([allowed], corpus, db) == []


def test_review_sheet_lists_unreviewed_only(corpus: Corpus) -> None:
    done = text_q(id="done-1").model_copy(update={"reviewed": True})
    sheet = review_sheet([text_q(id="todo-1"), done, numbers_q()], corpus)
    assert "todo-1" in sheet and "done-1" not in sheet
    assert f"**{QUOTE}**" in sheet
    assert URL in sheet
    assert "SELECT value FROM facts WHERE metric = 'revenue'" in sheet


# --- commands ---------------------------------------------------------------------------


@pytest.fixture
def env(data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolated settings with DATA_DIR set; returns the working directory."""
    monkeypatch.chdir(tmp_path)
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    monkeypatch.setenv("QDRANT_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    get_settings.cache_clear()
    return tmp_path


def write_questions(path: Path, questions: list[Question]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    save_questions(path, questions)
    return path


@pytest.mark.parametrize("command", [["check"], ["review"], ["approve", "x"]])
def test_missing_question_file(env: Path, command: list[str]) -> None:
    path = env / "nope.jsonl"
    result = runner.invoke(cli.app, ["questions", *command, "--questions", str(path)])
    assert result.exit_code == 1
    assert f"No question file at {path}." in result.output
    assert result.exception is None or isinstance(result.exception, SystemExit)


def test_bad_question_file(env: Path) -> None:
    path = env / "bad.jsonl"
    path.write_text("not json\n", encoding="utf-8")
    result = runner.invoke(cli.app, ["questions", "check", "--questions", str(path)])
    assert result.exit_code == 1 and "line 1" in result.output


def test_check_command(env: Path) -> None:
    good = write_questions(env / "good.jsonl", [text_q(), numbers_q()])
    result = runner.invoke(cli.app, ["questions", "check", "--questions", str(good)])
    assert result.exit_code == 0, result.output
    assert "text: 1" in result.output and "numbers: 1" in result.output

    bad = write_questions(env / "bad.jsonl", [text_q(), numbers_q(expected=5.0)])
    result = runner.invoke(cli.app, ["questions", "check", "--questions", str(bad)])
    assert result.exit_code == 1 and "n1: " in result.output


def test_review_command_writes_sheet(env: Path) -> None:
    path = write_questions(env / "eval" / "questions.jsonl", [text_q()])
    result = runner.invoke(cli.app, ["questions", "review"])
    assert result.exit_code == 0, result.output
    sheet = (env / "eval" / "review.md").read_text(encoding="utf-8")
    assert f"**{QUOTE}**" in sheet and path.exists()
    assert "1" in result.output


def test_approve(env: Path) -> None:
    path = write_questions(env / "q.jsonl", [text_q(id="a"), text_q(id="b")])
    result = runner.invoke(cli.app, ["questions", "approve", "a", "--questions", str(path)])
    assert result.exit_code == 0, result.output
    assert [q.reviewed for q in load_questions(path)] == [True, False]


def test_approve_unknown_id_changes_nothing(env: Path) -> None:
    path = write_questions(env / "q.jsonl", [text_q(id="a"), text_q(id="b")])
    before = path.read_bytes()
    result = runner.invoke(cli.app, ["questions", "approve", "b", "zzz", "--questions", str(path)])
    assert result.exit_code == 1 and "zzz" in result.output
    assert path.read_bytes() == before


def test_years_that_are_not_numbers_are_a_problem(corpus: Corpus, data_dir: Path) -> None:
    problems = check_questions([text_q(years=["FY2023"])], corpus, data_dir / "numbers.duckdb")
    assert len(problems) == 1 and problems[0].startswith("t1: ")
    assert "metadata.years" in problems[0]


@pytest.mark.parametrize("command", ["check", "review"])
def test_no_downloaded_filings(env: Path, data_dir: Path, command: str) -> None:
    path = write_questions(env / "q.jsonl", [text_q()])
    (data_dir / "raw" / "manifest.jsonl").unlink()
    result = runner.invoke(cli.app, ["questions", command, "--questions", str(path)])
    assert result.exit_code == 1
    assert "Run `ledgerlens download` first." in result.output
    assert result.exception is None or isinstance(result.exception, SystemExit)


def test_bad_settings_name_the_field(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = write_questions(env / "q.jsonl", [text_q()])
    monkeypatch.setenv("EMBED_DIM", "many")
    get_settings.cache_clear()
    result = runner.invoke(cli.app, ["questions", "check", "--questions", str(path)])
    assert result.exit_code == 2
    assert "Bad settings. EMBED_DIM: " in result.output
