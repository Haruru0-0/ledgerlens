from dataclasses import dataclass
from datetime import date

import edgar
import pytest
from edgar.exceptions import TooManyRequestsError
from edgar.sgml.sgml_parser import SECHTMLResponseError

from ledgerlens.config import Company
from ledgerlens.ratelimit import RateLimiter
from ledgerlens.sec.download import (
    EdgarSource,
    FilingMeta,
    download_filings,
    read_manifest,
    select_10k,
)

APPLE = [Company("AAPL", "Apple")]


def _meta(ticker: str, fiscal_year: int) -> FilingMeta:
    return FilingMeta(
        ticker=ticker,
        company="Apple Inc.",
        cik="320193",
        fiscal_year=fiscal_year,
        period_end=date(fiscal_year, 9, 28),
        accession=f"0000320193-{fiscal_year % 100}-000001",
        url=f"https://example.test/{fiscal_year}",
    )


class FakeSource:
    def __init__(self) -> None:
        self.fetch_calls = 0

    def find_10k(self, ticker: str, fiscal_year: int) -> FilingMeta | None:
        if ticker == "AAPL" and fiscal_year in (2023, 2024):
            return _meta(ticker, fiscal_year)
        return None

    def fetch_html(self, meta: FilingMeta) -> str:
        self.fetch_calls += 1
        return "<html>fake</html>"


def test_download_writes_html_and_manifest(tmp_path):
    rep = download_filings(APPLE, range(2022, 2025), tmp_path, FakeSource())
    assert {r.fiscal_year for r in rep.downloaded} == {2023, 2024}
    assert rep.missing == [("AAPL", 2022)]
    assert (tmp_path / rep.downloaded[0].html_path).read_text() == "<html>fake</html>"
    assert len(read_manifest(tmp_path)) == 2


def test_manifest_round_trips_records(tmp_path):
    rep = download_filings(APPLE, range(2023, 2025), tmp_path, FakeSource())
    assert read_manifest(tmp_path) == rep.downloaded
    first = rep.downloaded[0]
    assert first.html_path == "raw/AAPL/2023_0000320193-23-000001.html"
    assert first.period_end == date(2023, 9, 28)


def test_read_manifest_without_file_is_empty(tmp_path):
    assert read_manifest(tmp_path) == []


def test_download_rerun_skips_existing(tmp_path):
    src = FakeSource()
    download_filings(APPLE, range(2023, 2025), tmp_path, src)
    rep = download_filings(APPLE, range(2023, 2025), tmp_path, src)
    assert rep.downloaded == [] and len(rep.skipped) == 2
    assert src.fetch_calls == 2
    assert len(read_manifest(tmp_path)) == 2


def test_download_restores_deleted_file_without_duplicating_manifest(tmp_path):
    src = FakeSource()
    first = download_filings(APPLE, range(2023, 2024), tmp_path, src)
    (tmp_path / first.downloaded[0].html_path).unlink()
    rep = download_filings(APPLE, range(2023, 2024), tmp_path, src)
    assert len(rep.downloaded) == 1
    assert (tmp_path / rep.downloaded[0].html_path).exists()
    assert len(read_manifest(tmp_path)) == 1


@pytest.mark.parametrize("failing", ["find_10k", "fetch_html"])
def test_download_logs_errors_and_continues(tmp_path, caplog, failing):
    class Flaky(FakeSource):
        def find_10k(self, ticker, fiscal_year):
            if failing == "find_10k" and fiscal_year == 2023:
                raise RuntimeError("boom")
            return super().find_10k(ticker, fiscal_year)

        def fetch_html(self, meta):
            if failing == "fetch_html" and meta.fiscal_year == 2023:
                raise RuntimeError("boom")
            return super().fetch_html(meta)

    rep = download_filings(APPLE, range(2023, 2025), tmp_path, Flaky())
    assert rep.missing == [("AAPL", 2023)]
    assert [r.fiscal_year for r in rep.downloaded] == [2024]
    assert [r.fiscal_year for r in read_manifest(tmp_path)] == [2024]
    assert "boom" in caplog.text


@dataclass
class FakeDocument:
    body: str | bytes | None = "<html>primary</html>"
    empty: bool = False
    binary: bool = False

    def is_binary(self) -> bool:
        return self.binary

    def download(self) -> str | bytes | None:
        return self.body


@dataclass
class FakeHomepage:
    primary_html_document: FakeDocument | None


@dataclass
class FakeFiling:
    accession_no: str
    report_date: str
    filing_date: date
    form: str = "10-K"
    cik: int = 200406
    company: str = "JOHNSON & JOHNSON"
    url: str = "https://example.test/index.html"
    body: str | None = "<html>jnj</html>"

    def html(self) -> str | None:
        return self.body

    @property
    def homepage(self) -> FakeHomepage:
        return FakeHomepage(FakeDocument())


FILINGS = [
    FakeFiling("fy23-amended", "2023-12-31", date(2024, 6, 1), form="10-K/A"),
    FakeFiling("fy23-refiled", "2023-12-31", date(2024, 3, 1)),
    FakeFiling("fy23-first", "2023-12-31", date(2024, 2, 16)),
    FakeFiling("fy22", "2023-01-01", date(2023, 2, 16)),
    FakeFiling("no-period", "", date(2025, 1, 1)),
]


@pytest.mark.parametrize(
    ("fiscal_year", "accession"), [(2022, "fy22"), (2023, "fy23-refiled"), (2024, None)]
)
def test_select_10k(fiscal_year, accession):
    chosen = select_10k(FILINGS, fiscal_year)
    assert (chosen.accession_no if chosen else None) == accession


@pytest.fixture
def fake_edgar(monkeypatch):
    """Replace the edgartools entry points; return the log of calls made to them."""
    log: list[object] = []

    class FakeCompany:
        def __init__(self, ticker: str) -> None:
            log.append(("Company", ticker))

        def get_filings(self, **kwargs: object) -> list[FakeFiling]:
            log.append(("get_filings", kwargs))
            return FILINGS

    monkeypatch.setenv("EDGAR_RATE_LIMIT_PER_SEC", "9")
    monkeypatch.setattr(edgar, "set_identity", lambda ua: log.append(("identity", ua)))
    monkeypatch.setattr(edgar, "Company", FakeCompany)
    return log


class CountingLimiter(RateLimiter):
    def __init__(self) -> None:
        super().__init__(max_calls=8, period_s=1.0)
        self.acquired = 0

    def acquire(self) -> None:
        self.acquired += 1


def test_edgar_source_finds_and_fetches(fake_edgar):
    limiter = CountingLimiter()
    source = EdgarSource("Test Agent test@example.com", limiter)

    meta = source.find_10k("JNJ", 2022)

    assert meta == FilingMeta(
        ticker="JNJ",
        company="JOHNSON & JOHNSON",
        cik="200406",
        fiscal_year=2022,
        period_end=date(2023, 1, 1),
        accession="fy22",
        url="https://example.test/index.html",
    )
    assert fake_edgar == [
        ("identity", "Test Agent test@example.com"),
        ("Company", "JNJ"),
        ("get_filings", {"form": "10-K", "amendments": False}),
    ]
    assert limiter.acquired == 2
    assert source.fetch_html(meta) == "<html>jnj</html>"
    assert limiter.acquired == 3


def test_edgar_source_lists_each_ticker_once(fake_edgar):
    limiter = CountingLimiter()
    source = EdgarSource("Test Agent test@example.com", limiter)
    source.find_10k("JNJ", 2022)
    source.find_10k("JNJ", 2023)
    assert source.find_10k("JNJ", 2020) is None
    assert limiter.acquired == 2


def test_edgar_source_rejects_filing_without_html(fake_edgar, monkeypatch):
    monkeypatch.setattr(FakeFiling, "html", lambda self: None)
    source = EdgarSource("Test Agent test@example.com", CountingLimiter())
    meta = source.find_10k("JNJ", 2022)
    assert meta is not None
    with pytest.raises(ValueError, match="no HTML"):
        source.fetch_html(meta)


def test_edgar_source_caps_edgartools_own_request_rate(fake_edgar):
    import os

    EdgarSource("Test Agent test@example.com", RateLimiter(max_calls=8, period_s=1.0))
    assert os.environ["EDGAR_RATE_LIMIT_PER_SEC"] == "8"


def _sec_error_page(self: FakeFiling) -> str:
    """What edgartools raises when SEC answers the full-submission request with a web page."""
    raise SECHTMLResponseError("SEC returned HTML or XML content instead of SGML")


def _serve_primary_document(monkeypatch: pytest.MonkeyPatch, document: FakeDocument | None):
    monkeypatch.setattr(FakeFiling, "html", _sec_error_page)
    monkeypatch.setattr(FakeFiling, "homepage", property(lambda self: FakeHomepage(document)))


@pytest.mark.parametrize("body", ["<html>primary</html>", b"<html>primary</html>"])
def test_edgar_source_falls_back_to_primary_document(fake_edgar, monkeypatch, caplog, body):
    _serve_primary_document(monkeypatch, FakeDocument(body))
    limiter = CountingLimiter()
    source = EdgarSource("Test Agent test@example.com", limiter)
    meta = source.find_10k("JNJ", 2022)
    assert meta is not None

    assert source.fetch_html(meta) == "<html>primary</html>"
    assert limiter.acquired == 2 + 3  # the listing, then submission, index page and document
    assert "fy22" in caplog.text
    assert "test@example.com" not in caplog.text


@pytest.mark.parametrize(
    "document",
    [None, FakeDocument(empty=True), FakeDocument(binary=True), FakeDocument(body="")],
    ids=["none", "empty", "binary", "blank-download"],
)
def test_edgar_source_rejects_unusable_primary_document(fake_edgar, monkeypatch, document):
    _serve_primary_document(monkeypatch, document)
    source = EdgarSource("Test Agent test@example.com", CountingLimiter())
    meta = source.find_10k("JNJ", 2022)
    assert meta is not None
    with pytest.raises(ValueError, match="no HTML"):
        source.fetch_html(meta)


def test_edgar_source_does_not_fall_back_when_sec_throttles(fake_edgar, monkeypatch):
    def throttled(self: FakeFiling) -> str:
        raise TooManyRequestsError("https://www.sec.gov/x")

    monkeypatch.setattr(FakeFiling, "html", throttled)
    limiter = CountingLimiter()
    source = EdgarSource("Test Agent test@example.com", limiter)
    meta = source.find_10k("JNJ", 2022)
    assert meta is not None
    with pytest.raises(TooManyRequestsError):
        source.fetch_html(meta)
    assert limiter.acquired == 2 + 1
