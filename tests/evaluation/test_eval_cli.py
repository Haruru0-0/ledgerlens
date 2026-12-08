"""Tests of `ledgerlens eval-retrieval`. The retriever is faked: no network, no Qdrant."""

import json
import shutil
from collections.abc import Iterator
from dataclasses import asdict, replace
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from qdrant_client.http.exceptions import ResponseHandlingException
from ragprobe.questions import Passage, Question, save_questions
from typer.testing import CliRunner

from ledgerlens import cli
from ledgerlens.config import Settings, get_settings
from ledgerlens.embed import ModelUnavailable
from ledgerlens.evaluation import cli as eval_cli
from ledgerlens.evaluation.corpus import Corpus
from ledgerlens.models import Chunk, FilingRecord, Filters, SearchHit
from ledgerlens.ratelimit import DailyQuotaExceeded
from ledgerlens.rerank import RerankQuotaExceeded
from ledgerlens.store import CollectionMismatch

FIXTURES = Path(__file__).parent.parent / "fixtures"
ACCESSION = "0001-23-000001"
QUOTE = "The company's results can be affected by many factors, including global economic"
ALL_SETUPS = ["dense", "hybrid", "hybrid-cohere", "hybrid-local"]
runner = CliRunner()


def make_data(data_dir: Path) -> FilingRecord:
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
        url="https://example.com/acme-2023",
        html_path="raw/acme_2023.html",
    )
    line = json.dumps(asdict(record) | {"period_end": record.period_end.isoformat()})
    (raw / "manifest.jsonl").write_text(line + "\n", encoding="utf-8")
    return record


def text_q(id: str, *, reviewed: bool = True, dev: bool = False, quote: str = QUOTE) -> Question:
    return Question(
        id=id,
        type="text",
        question="What can affect the results?",
        answer="Economic conditions and more.",
        evidence=[[Passage(doc_id=ACCESSION, section="1A", quote=quote)]],
        metadata={"tickers": ["ACME"], "years": [2023]},
        reviewed=reviewed,
        dev=dev,
    )


class FakeRetriever:
    """Returns the chunk that holds QUOTE; can raise an error on the n-th search."""

    def __init__(self, chunk: Chunk, error: Exception | None, fail_on: int) -> None:
        self.chunk = chunk
        self.error = error
        self.fail_on = fail_on
        self.calls: list[Filters | None] = []

    def search(
        self, query: str, filters: Filters | None = None, k: int = 10, candidates: int = 30
    ) -> list[SearchHit]:
        self.calls.append(filters)
        if self.error is not None and len(self.calls) == self.fail_on:
            raise self.error
        return [SearchHit(self.chunk, 1.0)]


class Services:
    def __init__(self, record: FilingRecord, data_dir: Path) -> None:
        corpus = Corpus([record], data_dir)
        section = corpus.section_text(ACCESSION, "1A")
        assert section is not None
        start = section.index(QUOTE)
        self.chunk = Chunk(
            id="c1",
            accession=ACCESSION,
            ticker="ACME",
            fiscal_year=2023,
            item="1A",
            title="Risk Factors",
            url=record.url,
            text=section[start : start + 200],
            start_char=start,
            end_char=start + 200,
            strategy="fixed",
        )
        self.built: list[tuple[str, str | None, str]] = []  # (mode, rerank, collection)
        self.errors: dict[str, tuple[Exception, int]] = {}  # setup rerank -> (error, n-th call)
        self.retrievers: list[FakeRetriever] = []

    def build_retriever(
        self, s: Settings, cache: Any, mode: str = "hybrid", rerank: str | None = None
    ) -> FakeRetriever:
        self.built.append((mode, rerank, s.collection))
        error, fail_on = self.errors.get(f"{mode}/{rerank}", (None, 0))
        retriever = FakeRetriever(self.chunk, error, fail_on)
        self.retrievers.append(retriever)
        return retriever


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Services]:
    data_dir = tmp_path / "data"
    record = make_data(data_dir)
    monkeypatch.chdir(tmp_path)
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    monkeypatch.setenv("QDRANT_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("COHERE_API_KEY", "test-key")
    get_settings.cache_clear()
    services = Services(record, data_dir)
    monkeypatch.setattr(eval_cli, "build_retriever", services.build_retriever)
    write_questions(
        [
            text_q("q1", dev=True),
            text_q("q2"),
            text_q("q3", reviewed=False, dev=True),
        ]
    )
    yield services
    get_settings.cache_clear()


def write_questions(questions: list[Question], path: Path = Path("eval/questions.jsonl")) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    save_questions(path, questions)


def invoke(*args: str) -> Any:
    return runner.invoke(cli.app, ["eval-retrieval", *args])


def out_files(out: Path = Path("eval/results")) -> list[str]:
    return sorted(p.name for p in out.iterdir()) if out.exists() else []


def no_traceback(result: Any) -> bool:
    return result.exception is None or isinstance(result.exception, SystemExit)


def test_four_setups_write_four_files_and_a_table(env: Services) -> None:
    result = invoke()
    assert result.exit_code == 0, result.output
    assert out_files() == sorted([*(f"{n}.json" for n in ALL_SETUPS), "baseline.md"])
    assert [(m, r) for m, r, _ in env.built] == [
        ("dense", "none"),
        ("hybrid", "none"),
        ("hybrid", "cohere"),
        ("hybrid", "local"),
    ]
    table = Path("eval/results/baseline.md").read_text(encoding="utf-8")
    rows = [line for line in table.splitlines() if line.startswith("| ") and "---" not in line]
    assert [row.split("|")[1].strip() for row in rows[1:]] == ALL_SETUPS
    assert table.strip() in result.output

    run = json.loads(Path("eval/results/hybrid-cohere.json").read_text(encoding="utf-8"))
    assert run["name"] == "hybrid-cohere"
    assert [q["id"] for q in run["questions"]] == ["q1", "q2"]  # approved only
    assert run["metrics"]["recall@5"] == 1.0
    s = get_settings()
    assert run["config"] == {
        "mode": "hybrid",
        "rerank": "cohere",
        "reranker_model": s.cohere_model,
        "embed_provider": s.embed_provider,
        "embed_model": s.local_embed_model,
        "collection": s.collection,
        "filters": True,
        "k": 10,
        "candidates": 30,
    }
    local = json.loads(Path("eval/results/hybrid-local.json").read_text(encoding="utf-8"))
    assert local["config"]["reranker_model"] == s.local_reranker_model
    dense = json.loads(Path("eval/results/dense.json").read_text(encoding="utf-8"))
    assert dense["config"]["reranker_model"] is None
    assert "1 GB" in result.output  # the note before the first local run


def test_cohere_quota_skips_that_setup_only(env: Services) -> None:
    env.errors["hybrid/cohere"] = (RerankQuotaExceeded("Cohere trial limit reached"), 2)
    result = invoke()
    assert result.exit_code == 1
    assert no_traceback(result)
    assert out_files() == ["baseline.md", "dense.json", "hybrid-local.json", "hybrid.json"]
    assert "Cohere trial limit reached" in result.output
    assert "re-run later: finished calls are cached" in result.output
    table = Path("eval/results/baseline.md").read_text(encoding="utf-8")
    assert "hybrid-cohere" not in table and "hybrid-local" in table


@pytest.mark.parametrize(
    "error", [DailyQuotaExceeded("embed quota used up"), ModelUnavailable("no model here")]
)
def test_other_per_setup_stops(env: Services, error: Exception) -> None:
    env.errors["dense/none"] = (error, 1)
    result = invoke("--setup", "dense", "--setup", "hybrid")
    assert result.exit_code == 1 and no_traceback(result)
    assert out_files() == ["baseline.md", "hybrid.json"]
    assert str(error) in result.output


def test_no_setup_succeeds_writes_no_table(env: Services) -> None:
    env.errors["dense/none"] = (DailyQuotaExceeded("embed quota used up"), 1)
    result = invoke("--setup", "dense")
    assert result.exit_code == 1 and no_traceback(result)
    assert out_files() == []


def test_zero_approved_questions(env: Services) -> None:
    write_questions([text_q("q1", reviewed=False)])
    result = invoke()
    assert result.exit_code == 1 and no_traceback(result)
    assert "No approved text questions. Run `ledgerlens questions review`." in result.output
    assert out_files() == [] and env.built == []


def test_dev_keeps_only_dev_questions(env: Services) -> None:
    result = invoke("--setup", "dense", "--dev")
    assert result.exit_code == 0, result.output
    assert out_files() == ["baseline-dev.md", "dense-dev.json"]
    run = json.loads(Path("eval/results/dense-dev.json").read_text(encoding="utf-8"))
    assert [q["id"] for q in run["questions"]] == ["q1"]


def test_dev_include_unreviewed_no_filters_suffixes(env: Services, tmp_path: Path) -> None:
    out = tmp_path / "deep" / "results"
    result = invoke(
        "--setup", "hybrid", "--dev", "--include-unreviewed", "--no-filters", "--out", str(out)
    )
    assert result.exit_code == 0, result.output
    assert out_files(out) == ["baseline-dev-nofilter-draft.md", "hybrid-dev-nofilter-draft.json"]
    run = json.loads((out / "hybrid-dev-nofilter-draft.json").read_text(encoding="utf-8"))
    assert [q["id"] for q in run["questions"]] == ["q1", "q3"]
    assert run["config"]["filters"] is False
    assert env.retrievers[0].calls == [None, None]


def test_include_unreviewed_filenames_end_draft(env: Services) -> None:
    result = invoke("--setup", "dense", "--dev", "--include-unreviewed")
    assert result.exit_code == 0, result.output
    assert out_files() == ["baseline-dev-draft.md", "dense-dev-draft.json"]


def test_stale_index_stops_with_force_hint(env: Services) -> None:
    env.chunk = replace(env.chunk, text="not the filing text")
    result = invoke()
    assert result.exit_code == 1 and no_traceback(result)
    assert "--force" in result.output
    assert out_files() == [] and len(env.built) == 1


def test_missing_evidence_stops(env: Services) -> None:
    quote = "This sentence does not appear anywhere in the filing at all, honestly."
    write_questions([text_q("q1", quote=quote)])
    result = invoke()
    assert result.exit_code == 1 and no_traceback(result)
    assert "q1" in result.output
    assert out_files() == []


@pytest.mark.parametrize(
    "error",
    [
        CollectionMismatch("Collection 'x' has the wrong schema."),
        ResponseHandlingException(ConnectionError("refused")),
    ],
)
def test_store_errors_stop_the_command(env: Services, error: Exception) -> None:
    env.errors["dense/none"] = (error, 1)
    result = invoke()
    assert result.exit_code == 1 and no_traceback(result)
    assert out_files() == [] and len(env.built) == 1


def test_missing_cohere_key_exits_2_before_any_run(
    env: Services, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("COHERE_API_KEY")
    get_settings.cache_clear()
    result = invoke()
    assert result.exit_code == 2 and "COHERE_API_KEY" in result.output
    assert env.built == [] and out_files() == []


def test_no_cohere_key_needed_without_cohere_setup(
    env: Services, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("COHERE_API_KEY")
    get_settings.cache_clear()
    result = invoke("--setup", "dense", "--setup", "hybrid-local")
    assert result.exit_code == 0, result.output


def test_unknown_setup_is_a_usage_error(env: Services) -> None:
    result = invoke("--setup", "bm25")
    assert result.exit_code == 2 and env.built == []


def test_collection_option(env: Services) -> None:
    result = invoke("--setup", "dense", "--collection", "chunks_other")
    assert result.exit_code == 0, result.output
    assert env.built[0][2] == "chunks_other"
    run = json.loads(Path("eval/results/dense.json").read_text(encoding="utf-8"))
    assert run["config"]["collection"] == "chunks_other"


def test_missing_question_file(env: Services, tmp_path: Path) -> None:
    path = tmp_path / "nope.jsonl"
    result = invoke("--questions", str(path))
    assert result.exit_code == 1 and no_traceback(result)
    assert f"No question file at {path}." in result.output


def table_rows(path: Path = Path("eval/results/baseline.md")) -> list[str]:
    table = path.read_text(encoding="utf-8")
    rows = [line for line in table.splitlines() if line.startswith("| ") and "---" not in line]
    return [row.split("|")[1].strip() for row in rows[1:]]


def test_rerun_of_one_setup_completes_the_table(env: Services) -> None:
    env.errors["hybrid/cohere"] = (RerankQuotaExceeded("Cohere trial limit reached"), 2)
    result = invoke()
    assert result.exit_code == 1 and no_traceback(result)
    assert table_rows() == ["dense", "hybrid", "hybrid-local"]

    env.errors.clear()
    result = invoke("--setup", "hybrid-cohere")
    assert result.exit_code == 0, result.output
    assert table_rows() == ALL_SETUPS
    assert [(m, r) for m, r, _ in env.built[-1:]] == [("hybrid", "cohere")]


def test_result_files_from_other_questions_are_left_out(env: Services) -> None:
    result = invoke("--setup", "dense")
    assert result.exit_code == 0, result.output
    results = Path("eval/results")
    stale = json.loads((results / "dense.json").read_text(encoding="utf-8"))
    stale["name"], stale["digest"] = "hybrid", "0" * 64
    (results / "hybrid.json").write_text(json.dumps(stale), encoding="utf-8")
    (results / "hybrid-local.json").write_text("not json", encoding="utf-8")

    result = invoke("--setup", "dense")
    assert result.exit_code == 0, result.output
    assert table_rows() == ["dense"]
    assert "hybrid.json" in result.output and "hybrid-local.json" in result.output


def test_no_downloaded_filings(env: Services) -> None:
    get_settings().data_dir.joinpath("raw", "manifest.jsonl").unlink()
    result = invoke()
    assert result.exit_code == 1 and no_traceback(result)
    assert "Run `ledgerlens download` first." in result.output
    assert env.built == [] and out_files() == []
