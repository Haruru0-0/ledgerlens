"""Data models shared across ingestion, chunking and retrieval."""

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class FilingRecord:
    ticker: str
    company: str
    cik: str
    fiscal_year: int
    period_end: date
    accession: str
    url: str
    html_path: str  # relative to DATA_DIR


@dataclass(frozen=True)
class Section:
    accession: str
    ticker: str
    fiscal_year: int
    item: str  # e.g. "1A", "7"
    title: str
    text: str
    url: str


@dataclass(frozen=True)
class Chunk:
    id: str
    accession: str
    ticker: str
    fiscal_year: int
    item: str
    title: str
    url: str
    text: str
    start_char: int
    end_char: int
    strategy: str


@dataclass(frozen=True)
class Filters:
    tickers: list[str] | None = None
    years: list[int] | None = None
    items: list[str] | None = None


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float


def fiscal_year_of(end: date) -> int:
    """Fiscal year of a period ending on `end`.

    Some 52/53-week companies end a fiscal year in early January; a period ending
    January 1-7 belongs to the previous calendar year.
    """
    if end.month == 1 and end.day <= 7:
        return end.year - 1
    return end.year
