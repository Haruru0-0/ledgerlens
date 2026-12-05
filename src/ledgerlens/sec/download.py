"""Download 10-K filings and record them in a manifest."""

import json
import logging
import os
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Protocol

from ledgerlens.config import Company
from ledgerlens.models import FilingRecord, fiscal_year_of
from ledgerlens.ratelimit import RateLimiter

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FilingMeta:
    ticker: str
    company: str
    cik: str
    fiscal_year: int
    period_end: date
    accession: str
    url: str


class FilingSource(Protocol):
    def find_10k(self, ticker: str, fiscal_year: int) -> FilingMeta | None:
        """Return the 10-K for the fiscal year, or None if there is none."""
        ...

    def fetch_html(self, meta: FilingMeta) -> str:
        """Return the HTML of a filing returned by `find_10k`."""
        ...


class ListedFiling(Protocol):
    """The attributes of an edgartools filing that selection needs; none cost a request."""

    @property
    def form(self) -> str: ...
    @property
    def report_date(self) -> str: ...  # period of report, "YYYY-MM-DD" or ""
    @property
    def filing_date(self) -> date: ...
    @property
    def accession_no(self) -> str: ...


def select_10k[F: ListedFiling](filings: Iterable[F], fiscal_year: int) -> F | None:
    """Return the latest filed original 10-K whose period falls in `fiscal_year`."""
    matches = [
        f
        for f in filings
        if f.form == "10-K"
        and f.report_date
        and fiscal_year_of(date.fromisoformat(f.report_date)) == fiscal_year
    ]
    return max(matches, key=lambda f: f.filing_date, default=None)


class EdgarSource:
    """10-K filings from SEC EDGAR, through edgartools."""

    def __init__(self, user_agent: str, limiter: RateLimiter) -> None:
        # One edgartools call can make several requests, which `limiter` cannot see, so
        # edgartools' own limiter gets the same rate. It is read when edgartools first
        # sets up its HTTP client, hence before the import.
        rate = max(1, int(limiter.max_calls / limiter.period_s))
        os.environ["EDGAR_RATE_LIMIT_PER_SEC"] = str(rate)
        import edgar

        edgar.set_identity(user_agent)
        self._limiter = limiter
        self._listings: dict[str, list[Any]] = {}
        self._found: dict[str, Any] = {}  # accession -> edgartools filing

    def find_10k(self, ticker: str, fiscal_year: int) -> FilingMeta | None:
        # `period_of_report` would download each filing; `report_date` comes with the list.
        filing = select_10k(self._list_10ks(ticker), fiscal_year)
        if filing is None:
            return None
        self._found[filing.accession_no] = filing
        return FilingMeta(
            ticker=ticker,
            company=filing.company,
            cik=str(filing.cik),
            fiscal_year=fiscal_year,
            period_end=date.fromisoformat(filing.report_date),
            accession=filing.accession_no,
            url=filing.url,
        )

    def fetch_html(self, meta: FilingMeta) -> str:
        from edgar.sgml.sgml_parser import SECHTMLResponseError

        filing = self._found[meta.accession]
        self._limiter.acquire()
        try:
            html: str | None = filing.html()
        except SECHTMLResponseError:
            # SEC answered the full-submission request with a web page. edgartools falls
            # back to the index page for other unreadable submissions, but not for this
            # one: it takes it to mean that SEC could not be reached.
            logger.warning(
                "no full submission for %s, fetching the primary document", meta.accession
            )
            html = self._fetch_primary_document(filing)
        if not html:
            raise ValueError(f"filing {meta.accession} has no HTML document")
        return html

    def _fetch_primary_document(self, filing: Any) -> str | None:
        """Return the filing's main document, found through its index page."""
        self._limiter.acquire()
        document = filing.homepage.primary_html_document
        if document is None or document.empty or document.is_binary():
            return None
        self._limiter.acquire()
        content: str | bytes | None = document.download()  # raises on an HTTP error status
        return content.decode("utf-8") if isinstance(content, bytes) else content

    def _list_10ks(self, ticker: str) -> list[Any]:
        if ticker not in self._listings:
            import edgar

            self._limiter.acquire()
            company = edgar.Company(ticker)
            self._limiter.acquire()
            self._listings[ticker] = list(company.get_filings(form="10-K", amendments=False))
        return self._listings[ticker]


@dataclass
class DownloadReport:
    downloaded: list[FilingRecord] = field(default_factory=list)
    skipped: list[FilingRecord] = field(default_factory=list)  # already on disk
    missing: list[tuple[str, int]] = field(default_factory=list)


def download_filings(
    companies: list[Company], years: range, data_dir: Path, source: FilingSource
) -> DownloadReport:
    """Save the HTML of each company's 10-K for each year under `data_dir/raw`.

    Filings already in the manifest and on disk are skipped without asking `source`.
    Filings that cannot be found or fetched are reported as missing.
    """
    report = DownloadReport()
    manifest = read_manifest(data_dir)
    on_disk = {(r.ticker, r.fiscal_year): r for r in manifest if (data_dir / r.html_path).exists()}
    recorded = {r.accession for r in manifest}
    for company in companies:
        for year in years:
            existing = on_disk.get((company.ticker, year))
            if existing is not None:
                report.skipped.append(existing)
                continue
            try:
                record = _download_one(company.ticker, year, data_dir, source)
            except Exception:
                logger.exception("failed to download %s FY%d", company.ticker, year)
                record = None
            else:
                if record is None:
                    logger.warning("no 10-K found for %s FY%d", company.ticker, year)
            if record is None:
                report.missing.append((company.ticker, year))
                continue
            if record.accession not in recorded:
                _append_manifest(data_dir, record)
                recorded.add(record.accession)
            report.downloaded.append(record)
    return report


def read_manifest(data_dir: Path) -> list[FilingRecord]:
    """Return the records of all downloaded filings."""
    path = _manifest_path(data_dir)
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        raw = json.loads(line)
        raw["period_end"] = date.fromisoformat(raw["period_end"])
        records.append(FilingRecord(**raw))
    return records


def _download_one(
    ticker: str, fiscal_year: int, data_dir: Path, source: FilingSource
) -> FilingRecord | None:
    meta = source.find_10k(ticker, fiscal_year)
    if meta is None:
        return None
    html = source.fetch_html(meta)
    html_path = f"raw/{ticker}/{fiscal_year}_{meta.accession}.html"
    target = data_dir / html_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(html, encoding="utf-8", newline="")
    return FilingRecord(**asdict(meta), html_path=html_path)


def _manifest_path(data_dir: Path) -> Path:
    return data_dir / "raw" / "manifest.jsonl"


def _append_manifest(data_dir: Path, record: FilingRecord) -> None:
    line = json.dumps(asdict(record) | {"period_end": record.period_end.isoformat()})
    with _manifest_path(data_dir).open("a", encoding="utf-8") as f:
        f.write(line + "\n")
