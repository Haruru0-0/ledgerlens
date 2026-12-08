"""Tests of the LedgerLens corpus and retrieval function for ragprobe. No network."""

import shutil
from datetime import date
from pathlib import Path
from typing import Any, cast

import pytest
from ragprobe.evidence import Span
from ragprobe.questions import Passage, Question

from ledgerlens.evaluation.corpus import Corpus, StaleIndex, retrieval_function
from ledgerlens.models import Chunk, FilingRecord, Filters, SearchHit
from ledgerlens.retrieve import Retriever

FIXTURES = Path(__file__).parent.parent / "fixtures"


def make_corpus(tmp_path: Path) -> Corpus:
    raw = tmp_path / "raw"
    raw.mkdir()
    shutil.copy(FIXTURES / "mini_10k.html", raw / "acme_2023.html")
    record = FilingRecord(
        ticker="ACME",
        company="Acme Corp",
        cik="1",
        fiscal_year=2023,
        period_end=date(2023, 9, 30),
        accession="0001-23-000001",
        url="https://example.com/acme-2023",
        html_path="raw/acme_2023.html",
    )
    return Corpus([record], tmp_path)


def chunk(corpus: Corpus, item: str, start: int, end: int, text: str | None = None) -> Chunk:
    section = corpus.section_text("0001-23-000001", item)
    assert section is not None
    return Chunk(
        id=f"c-{item}-{start}",
        accession="0001-23-000001",
        ticker="ACME",
        fiscal_year=2023,
        item=item,
        title="t",
        url="https://example.com/acme-2023",
        text=section[start:end] if text is None else text,
        start_char=start,
        end_char=end,
        strategy="fixed",
    )


class FakeRetriever:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.calls: list[dict[str, Any]] = []

    def search(
        self, query: str, filters: Filters | None = None, k: int = 10, candidates: int = 30
    ) -> list[SearchHit]:
        self.calls.append({"query": query, "filters": filters, "k": k, "candidates": candidates})
        return [SearchHit(c, 1.0) for c in self.chunks]


def question(**metadata: Any) -> Question:
    return Question(
        id="q1",
        type="text",
        question="What are the main risks?",
        answer="Many.",
        evidence=[
            [
                Passage(
                    doc_id="0001-23-000001",
                    section="1A",
                    quote="The company's results can be affected by many factors",
                )
            ]
        ],
        metadata=metadata,
    )


def test_section_text_and_url(tmp_path: Path) -> None:
    corpus = make_corpus(tmp_path)
    text = corpus.section_text("0001-23-000001", "1A")
    assert text is not None and text.startswith("MARKER-RISK")
    assert corpus.section_text("0001-23-000001", "9Z") is None
    assert corpus.section_text("unknown", "1A") is None
    assert corpus.url("0001-23-000001") == "https://example.com/acme-2023"
    assert corpus.url("unknown") is None


def test_section_text_parses_a_filing_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import ledgerlens.evaluation.corpus as module

    calls = []
    real = module.split_10k

    def counting(html: str, record: FilingRecord) -> Any:
        calls.append(record.accession)
        return real(html, record)

    monkeypatch.setattr(module, "split_10k", counting)
    corpus = make_corpus(tmp_path)
    corpus.section_text("0001-23-000001", "1A")
    corpus.section_text("0001-23-000001", "7")
    assert calls == ["0001-23-000001"]


def test_hits_become_spans(tmp_path: Path) -> None:
    corpus = make_corpus(tmp_path)
    fake = FakeRetriever([chunk(corpus, "1A", 0, 50), chunk(corpus, "7", 10, 80)])
    retrieve = retrieval_function(cast(Retriever, fake), corpus, k=7, candidates=21)
    spans = retrieve(question(tickers=["ACME"], years=[2023]))
    assert spans == [
        Span("0001-23-000001", "1A", 0, 50),
        Span("0001-23-000001", "7", 10, 80),
    ]
    call = fake.calls[0]
    assert call["query"] == "What are the main risks?"
    assert call["filters"] == Filters(tickers=["ACME"], years=[2023])
    assert (call["k"], call["candidates"]) == (7, 21)


def test_no_filters_when_turned_off(tmp_path: Path) -> None:
    corpus = make_corpus(tmp_path)
    fake = FakeRetriever([])
    retrieve = retrieval_function(cast(Retriever, fake), corpus, use_filters=False)
    retrieve(question(tickers=["ACME"], years=[2023]))
    assert fake.calls[0]["filters"] is None


def test_stale_chunk_raises(tmp_path: Path) -> None:
    corpus = make_corpus(tmp_path)
    fake = FakeRetriever([chunk(corpus, "1A", 0, 50, text="text from an older parser")])
    retrieve = retrieval_function(cast(Retriever, fake), corpus)
    with pytest.raises(StaleIndex, match="--force") as error:
        retrieve(question(tickers=["ACME"], years=[2023]))
    assert "0001-23-000001" in str(error.value)
