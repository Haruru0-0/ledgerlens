"""The filings as ragprobe sees them: `doc_id` is an accession number, `section` a 10-K Item."""

from pathlib import Path

from ragprobe.evidence import Span
from ragprobe.questions import Question
from ragprobe.runs import Retrieve

from ledgerlens.models import FilingRecord, Filters
from ledgerlens.retrieve import Retriever
from ledgerlens.sec.sections import split_10k


class StaleIndex(RuntimeError):
    """A retrieved chunk no longer matches the text the parser gives for its section."""


class Corpus:
    """The section texts of the downloaded filings, parsed on first use."""

    def __init__(self, records: list[FilingRecord], data_dir: Path) -> None:
        self._records = {record.accession: record for record in records}
        self._data_dir = data_dir
        self._sections: dict[str, dict[str, str]] = {}  # accession -> item -> text

    def record(self, accession: str) -> FilingRecord | None:
        return self._records.get(accession)

    def section_text(self, accession: str, item: str) -> str | None:
        """Return the text of one Item of a filing, or None if there is no such section."""
        record = self._records.get(accession)
        if record is None:
            return None
        if accession not in self._sections:
            html = (self._data_dir / record.html_path).read_text(encoding="utf-8")
            self._sections[accession] = {s.item: s.text for s in split_10k(html, record)}
        return self._sections[accession].get(item)

    def url(self, accession: str) -> str | None:
        record = self._records.get(accession)
        return None if record is None else record.url


def retrieval_function(
    retriever: Retriever,
    corpus: Corpus,
    *,
    use_filters: bool = True,
    k: int = 10,
    candidates: int = 30,
) -> Retrieve:
    """Return a ragprobe `Retrieve` that searches with `retriever`.

    Filters come from the question's `metadata["tickers"]` and `metadata["years"]`
    unless `use_filters` is false. Raises `StaleIndex` when a chunk's text is not the
    slice of its section that its offsets point to, since spans would then be wrong.
    """

    def retrieve(question: Question) -> list[Span]:
        filters = _filters(question) if use_filters else None
        spans = []
        for hit in retriever.search(question.question, filters, k=k, candidates=candidates):
            c = hit.chunk
            text = corpus.section_text(c.accession, c.item)
            if text is None or text[c.start_char : c.end_char] != c.text:
                raise StaleIndex(
                    f"Chunk {c.id} of filing {c.accession} ({c.ticker} FY{c.fiscal_year}, "
                    f"Item {c.item}) does not match the parsed filing: the index is older "
                    "than the parser. Run `ledgerlens ingest --force`."
                )
            spans.append(Span(c.accession, c.item, c.start_char, c.end_char))
        return spans

    return retrieve


def _filters(question: Question) -> Filters:
    tickers = [str(t).upper() for t in question.metadata.get("tickers") or []]
    years = [int(y) for y in question.metadata.get("years") or []]
    return Filters(tickers=tickers or None, years=years or None)
