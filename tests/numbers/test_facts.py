import json
from datetime import date
from pathlib import Path
from typing import Any

import duckdb
import httpx
import pytest

from ledgerlens.cache import DiskCache
from ledgerlens.config import Company, MetricDef, load_metric_map
from ledgerlens.numbers.facts import (
    FactRow,
    extract_facts,
    fetch_companyfacts,
    load_facts_duckdb,
)
from ledgerlens.ratelimit import RateLimiter

FIXTURE = Path(__file__).parents[1] / "fixtures" / "companyfacts_mini.json"
FIX = json.loads(FIXTURE.read_text(encoding="utf-8"))
CO = Company("FAKE", "Fake Corp")
METRICS = load_metric_map()
FY2023 = range(2023, 2024)
USER_AGENT = "Test Person test@example.com"


def _entry(
    val: float,
    end: str,
    *,
    start: str | None = None,
    filed: str = "2024-02-01",
    form: str = "10-K",
    accn: str = "a-1",
) -> dict[str, Any]:
    entry = {"val": val, "end": end, "filed": filed, "form": form, "accn": accn}
    if start is not None:
        entry["start"] = start
    return entry


def _anchor(
    end: str = "2023-12-31",
    start: str = "2023-01-01",
    *,
    filed: str = "2024-02-01",
    form: str = "10-K",
    accn: str = "a-1",
) -> dict[str, Any]:
    """An annual figure of no metric; it fixes the period end of the filing `accn`."""
    return _entry(1, end, start=start, filed=filed, form=form, accn=accn)


def _facts(unit: str = "USD", **tags: list[dict[str, Any]]) -> dict[str, Any]:
    return {"facts": {"us-gaap": {t: {"units": {unit: e}} for t, e in tags.items()}}}


def _row(
    companyfacts: dict[str, Any], metric: str, year: int = 2023, company: Company = CO
) -> FactRow:
    rows = extract_facts(companyfacts, company, METRICS, range(year, year + 1))
    return next(r for r in rows if r.metric == metric)


def test_restated_value_latest_filed_wins():
    rev = _row(FIX, "revenue")
    assert rev.value == 105 and rev.xbrl_tag == "Revenues"
    assert rev.source_accession == "0000000001-24-000001"
    assert rev.fiscal_year_end == date(2023, 9, 30)
    assert (rev.ticker, rev.company, rev.fiscal_year, rev.unit) == (
        "FAKE",
        "Fake Corp",
        2023,
        "USD",
    )


def test_missing_metric_is_none_not_zero():
    rows = extract_facts(FIX, CO, METRICS, FY2023)
    rd = next(r for r in rows if r.metric == "rd_expense")
    assert rd.value is None
    assert rd.source_accession is None and rd.xbrl_tag is None and rd.fiscal_year_end is None
    assert len(rows) == len(METRICS)


def test_reported_zero_is_kept_as_zero():
    facts = _facts(ProfitLoss=[_anchor()], Assets=[_entry(0, "2023-12-31")])
    assert _row(facts, "total_assets").value == 0.0


def test_one_row_per_metric_and_year_even_without_facts():
    rows = extract_facts({"facts": {}}, CO, METRICS, range(2020, 2025))
    assert len(rows) == len(METRICS) * 5
    assert len({(r.fiscal_year, r.metric) for r in rows}) == len(rows)
    assert all(r.value is None for r in rows)


@pytest.mark.parametrize(
    ("start", "expected"),
    [
        ("2023-01-16", None),  # 349 days
        ("2023-01-15", 7.0),  # 350
        ("2022-12-16", 7.0),  # 380
        ("2022-12-15", None),  # 381
        (None, None),
    ],
)
def test_duration_span_limits(start, expected):
    facts = _facts(ProfitLoss=[_anchor()], Revenues=[_entry(7, "2023-12-31", start=start)])
    assert _row(facts, "revenue").value == expected


def test_instant_metric_ignores_entries_with_a_start():
    facts = _facts(ProfitLoss=[_anchor()], Assets=[_entry(7, "2023-12-31", start="2023-01-01")])
    assert _row(facts, "total_assets").value is None


@pytest.mark.parametrize("form", ["10-Q", "10-K/A", "8-K"])
def test_only_10k_entries_count(form):
    facts = _facts(ProfitLoss=[_anchor()], Assets=[_entry(7, "2023-12-31", form=form)])
    assert _row(facts, "total_assets").value is None


def test_other_units_are_ignored():
    facts = _facts("EUR", ProfitLoss=[_anchor()], Assets=[_entry(7, "2023-12-31")])
    assert _row(facts, "total_assets").value is None


@pytest.mark.parametrize("end", ["2023-01-01", "2023-01-07"])
def test_period_ending_early_january_belongs_to_previous_year(end):
    facts = _facts(
        Revenues=[_entry(7, end, start="2022-01-02")],
        Assets=[_entry(9, end)],
    )
    rows = extract_facts(facts, CO, METRICS, range(2022, 2024))
    values = {(r.fiscal_year, r.metric): r.value for r in rows}
    assert values[2022, "revenue"] == 7 and values[2022, "total_assets"] == 9
    assert values[2023, "revenue"] is None and values[2023, "total_assets"] is None


def test_adoption_balance_on_january_first_is_not_the_year_end_balance():
    facts = _facts(
        ProfitLoss=[_anchor()],
        Assets=[
            _entry(500, "2023-12-31"),
            _entry(510, "2024-01-01", filed="2025-02-01", accn="a-2"),
        ],
    )
    row = _row(facts, "total_assets")
    assert (row.value, row.fiscal_year_end) == (500, date(2023, 12, 31))


def test_instant_after_september_year_end_is_not_the_year_end_balance():
    facts = _facts(
        ProfitLoss=[_anchor("2023-09-30", "2022-10-01")],
        Assets=[
            _entry(500, "2023-09-30"),
            _entry(450, "2023-10-27", filed="2024-11-01", accn="a-2"),
        ],
    )
    row = _row(facts, "total_assets")
    assert (row.value, row.fiscal_year_end) == (500, date(2023, 9, 30))


def test_interim_only_instant_is_missing():
    facts = _facts(ProfitLoss=[_anchor()], Assets=[_entry(400, "2023-06-30")])
    row = _row(facts, "total_assets")
    assert row.value is None and row.fiscal_year_end is None


def test_annual_span_not_ending_at_the_year_end_is_ignored():
    facts = _facts(
        ProfitLoss=[_anchor()],
        Revenues=[_entry(7, "2023-06-30", start="2022-07-01")],
    )
    assert _row(facts, "revenue").value is None


def test_year_without_an_anchor_is_missing():
    facts = _facts(Assets=[_entry(500, "2023-12-31")])
    assert _row(facts, "total_assets").value is None


@pytest.mark.parametrize(
    "anchor",
    [
        _anchor(form="10-Q"),
        _anchor(start="2023-10-01"),  # a quarter
    ],
)
def test_only_annual_figures_of_a_10k_anchor_a_year(anchor):
    facts = _facts(ProfitLoss=[anchor], Assets=[_entry(500, "2023-12-31")])
    assert _row(facts, "total_assets").value is None


def test_anchor_may_come_from_any_unit():
    facts = _facts(Assets=[_entry(500, "2023-12-31")])
    facts["facts"]["us-gaap"]["EarningsPerShareBasic"] = {"units": {"USD/shares": [_anchor()]}}
    assert _row(facts, "total_assets").value == 500


def test_filing_is_anchored_at_its_latest_annual_period():
    # The comparative year inside the same filing must not move the anchor of that filing.
    facts = _facts(
        ProfitLoss=[_anchor(), _anchor("2022-12-31", "2022-01-01")],
        Assets=[_entry(400, "2022-12-31"), _entry(500, "2023-12-31")],
    )
    assert _row(facts, "total_assets", 2023).value == 500
    assert _row(facts, "total_assets", 2022).value is None  # no filing of its own here


@pytest.mark.parametrize("reverse", [False, True])
def test_latest_filed_accession_decides_a_disputed_year_end(reverse):
    anchors = [
        _anchor("2023-06-30", "2022-07-01", filed="2023-08-01", accn="old"),
        _anchor(filed="2024-02-01", accn="new"),
    ]
    facts = _facts(
        ProfitLoss=anchors[::-1] if reverse else anchors,
        Assets=[_entry(400, "2023-06-30"), _entry(500, "2023-12-31")],
    )
    assert _row(facts, "total_assets").value == 500


def test_latest_filed_wins_among_year_end_balances():
    facts = _facts(
        ProfitLoss=[_anchor()],
        Assets=[
            _entry(505, "2023-12-31", filed="2024-08-01", accn="restated"),
            _entry(500, "2023-12-31", filed="2024-02-01", accn="original"),
            _entry(400, "2023-06-30", filed="2025-02-01", accn="interim"),
        ],
    )
    row = _row(facts, "total_assets")
    assert (row.value, row.source_accession) == (505, "restated")


def test_first_tag_with_a_value_wins_per_year():
    new_tag = "RevenueFromContractWithCustomerExcludingAssessedTax"
    facts = _facts(
        **{
            "Revenues": [
                _entry(1, "2022-12-31", start="2022-01-01", accn="fy22"),
                _entry(9, "2023-06-30", start="2022-07-01", accn="fy23"),  # not the year end
            ],
            new_tag: [
                _entry(2, "2022-12-31", start="2022-01-01", filed="2025-01-01", accn="fy22"),
                _entry(3, "2023-12-31", start="2023-01-01", accn="fy23"),
            ],
        }
    )
    first, second = _row(facts, "revenue", 2022), _row(facts, "revenue", 2023)
    assert (first.value, first.xbrl_tag) == (1, "Revenues")
    assert (second.value, second.xbrl_tag) == (3, new_tag)


def test_override_tags_used_for_jpm():
    m = next(m for m in load_metric_map() if m.name == "revenue")
    assert m.overrides["JPM"] == ["RevenuesNetOfInterestExpense"]


def test_override_replaces_default_tags():
    facts = _facts(
        Revenues=[_entry(1, "2023-12-31", start="2023-01-01")],
        RevenuesNetOfInterestExpense=[_entry(2, "2023-12-31", start="2023-01-01")],
    )
    assert _row(facts, "revenue", company=Company("JPM", "JPMorgan Chase")).value == 2
    assert _row(facts, "revenue").value == 1
    only_default = _facts(Revenues=[_entry(1, "2023-12-31", start="2023-01-01")])
    assert _row(only_default, "revenue", company=Company("JPM", "JPMorgan Chase")).value is None


JNJ = Company("JNJ", "Johnson & Johnson")
NOTED = MetricDef(
    name="revenue",
    description="d",
    kind="duration",
    unit="USD",
    tags=["Revenues"],
    notes={"JNJ": {2022: "Not comparable."}},
)


def _annual(val: float, year: int) -> dict[str, Any]:
    return _entry(
        val, f"{year}-12-31", start=f"{year}-01-01", filed=f"{year + 1}-02-01", accn=f"a-{year}"
    )


def test_note_set_only_on_configured_ticker_and_year():
    facts = _facts(Revenues=[_annual(1, 2021), _annual(2, 2022), _annual(3, 2023)])
    rows = extract_facts(facts, JNJ, [NOTED], range(2021, 2024))
    assert [(r.fiscal_year, r.note) for r in rows] == [
        (2021, None),
        (2022, "Not comparable."),
        (2023, None),
    ]
    other = extract_facts(facts, CO, [NOTED], range(2021, 2024))
    assert all(r.note is None for r in other)


def test_no_note_on_a_row_without_a_value():
    facts = _facts(ProfitLoss=[_annual(1, 2022)])  # the year exists, revenue does not
    (row,) = extract_facts(facts, JNJ, [NOTED], range(2022, 2023))
    assert row.value is None and row.note is None


def test_jnj_rd_expense_uses_only_the_tag_without_acquired_research():
    m = next(m for m in load_metric_map() if m.name == "rd_expense")
    assert m.overrides["JNJ"] == ["ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost"]
    facts = _facts(
        ResearchAndDevelopmentExpense=[_entry(0, "2023-12-31", start="2023-01-01")],
        ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost=[
            _entry(15, "2023-12-31", start="2023-01-01")
        ],
    )
    row = _row(facts, "rd_expense", company=JNJ)
    assert (row.value, row.xbrl_tag) == (
        15,
        "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost",
    )
    assert _row(facts, "rd_expense").value == 0  # other companies keep the default order


def test_real_metric_map_notes_jnj_2020_revenue_and_rd_expense():
    by_name = {m.name: m for m in METRICS}
    noted = {name: m.notes for name, m in by_name.items() if m.notes}
    assert set(noted) == {"revenue", "rd_expense"}
    for notes in noted.values():
        assert list(notes) == ["JNJ"] and list(notes["JNJ"]) == [2020]
        assert "consumer health" in notes["JNJ"][2020]


def test_metric_map_contents():
    by_name = {m.name: m for m in METRICS}
    assert {name: (m.kind, m.unit, m.tags) for name, m in by_name.items()} == {
        "revenue": (
            "duration",
            "USD",
            ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet"],
        ),
        "net_income": ("duration", "USD", ["NetIncomeLoss"]),
        "operating_income": ("duration", "USD", ["OperatingIncomeLoss"]),
        "rd_expense": (
            "duration",
            "USD",
            [
                "ResearchAndDevelopmentExpense",
                "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost",
            ],
        ),
        "total_assets": ("instant", "USD", ["Assets"]),
        "cash": ("instant", "USD", ["CashAndCashEquivalentsAtCarryingValue"]),
        "total_liabilities": ("instant", "USD", ["Liabilities"]),
        "operating_cash_flow": ("duration", "USD", ["NetCashProvidedByUsedInOperatingActivities"]),
    }
    assert all(m.description and "\n" not in m.description for m in METRICS)


def test_load_metric_map_works_from_any_directory(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert len(load_metric_map()) == 8


def test_load_metric_map_rejects_unknown_kind(tmp_path):
    path = tmp_path / "metrics.yaml"
    path.write_text(
        "metrics:\n  - {name: x, description: d, kind: instnat, unit: USD, tags: [Assets]}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="instnat"):
        load_metric_map(path)


def test_duckdb_load_and_query(tmp_path):
    db = tmp_path / "n.duckdb"
    load_facts_duckdb(extract_facts(FIX, CO, METRICS, FY2023), METRICS, db)
    con = duckdb.connect(str(db), read_only=True)
    try:
        assert con.execute("select value from facts where metric='revenue'").fetchone() == (105.0,)
        assert con.execute("select count(*) from facts where value is null").fetchone()[0] >= 1
        assert con.execute(
            "select fiscal_year, fiscal_year_end, xbrl_tag from facts where metric='total_assets'"
        ).fetchone() == (2023, date(2023, 9, 30), "Assets")
        assert con.execute("select count(*) from metrics").fetchone() == (len(METRICS),)
        assert con.execute("select unit from metrics where metric='cash'").fetchone() == ("USD",)
    finally:
        con.close()


def test_duckdb_facts_table_has_a_note_column_last(tmp_path):
    db = tmp_path / "n.duckdb"
    facts = _facts(Revenues=[_annual(2, 2022)])
    load_facts_duckdb(extract_facts(facts, JNJ, [NOTED], range(2022, 2023)), [NOTED], db)
    con = duckdb.connect(str(db), read_only=True)
    try:
        columns = [r[0] for r in con.execute("describe facts").fetchall()]
        assert columns[-1] == "note"
        assert con.execute("select note from facts").fetchone() == ("Not comparable.",)
    finally:
        con.close()


def test_duckdb_load_replaces_existing_tables(tmp_path):
    db = tmp_path / "nested" / "n.duckdb"
    rows = extract_facts(FIX, CO, METRICS, FY2023)
    load_facts_duckdb(rows, METRICS, db)
    load_facts_duckdb(rows, METRICS, db)
    con = duckdb.connect(str(db), read_only=True)
    try:
        assert con.execute("select count(*) from facts").fetchone() == (len(METRICS),)
        assert con.execute("select count(*) from metrics").fetchone() == (len(METRICS),)
    finally:
        con.close()


def test_duckdb_failed_load_keeps_previous_data(tmp_path):
    db = tmp_path / "n.duckdb"
    rows = extract_facts(FIX, CO, METRICS, FY2023)
    load_facts_duckdb(rows, METRICS, db)
    with pytest.raises(duckdb.ConstraintException):
        load_facts_duckdb(rows + rows[:1], METRICS, db)  # duplicate primary key
    con = duckdb.connect(str(db), read_only=True)
    try:
        assert con.execute("select count(*) from facts").fetchone() == (len(METRICS),)
    finally:
        con.close()


class CountingLimiter(RateLimiter):
    def __init__(self) -> None:
        super().__init__(max_calls=100, period_s=1.0)
        self.acquired = 0

    def acquire(self) -> None:
        self.acquired += 1


class FakeSec:
    """Answers with the given statuses or errors in turn; 200 carries a small body."""

    def __init__(self, *statuses: int | type[httpx.TransportError]) -> None:
        self.statuses = list(statuses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        status = self.statuses.pop(0)
        if not isinstance(status, int):
            raise status("simulated", request=request)
        return httpx.Response(status, json={"cik": 320193} if status == 200 else None)


def _fetch(sec: FakeSec, cache: DiskCache, limiter: RateLimiter, cik: str = "320193"):
    return fetch_companyfacts(
        cik,
        USER_AGENT,
        limiter,
        cache,
        transport=httpx.MockTransport(sec),
        sleep=lambda _: None,
    )


def test_fetch_sends_user_agent_to_padded_cik_url(tmp_path):
    sec, limiter = FakeSec(200), CountingLimiter()
    assert _fetch(sec, DiskCache(tmp_path / "c.db"), limiter) == {"cik": 320193}
    request = sec.requests[0]
    assert request.method == "GET"
    assert str(request.url) == "https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json"
    assert request.headers["User-Agent"] == USER_AGENT
    assert limiter.acquired == 1


def test_fetch_is_cached_under_companyfacts(tmp_path):
    sec, limiter = FakeSec(200), CountingLimiter()
    cache = DiskCache(tmp_path / "c.db")
    first = _fetch(sec, cache, limiter)
    assert _fetch(sec, cache, limiter, cik="0000320193") == first
    assert len(sec.requests) == 1 and limiter.acquired == 1
    assert cache.get("companyfacts", {"cik": "0000320193"}) == first


@pytest.mark.parametrize("status", [429, 500, 503])
def test_fetch_retries_and_limits_every_attempt(tmp_path, status):
    sec, limiter = FakeSec(status, status, 200), CountingLimiter()
    assert _fetch(sec, DiskCache(tmp_path / "c.db"), limiter) == {"cik": 320193}
    assert len(sec.requests) == 3 and limiter.acquired == 3


@pytest.mark.parametrize("error", [httpx.ConnectError, httpx.ReadTimeout])
def test_fetch_retries_transport_errors(tmp_path, error):
    sec, limiter = FakeSec(error, 200), CountingLimiter()
    assert _fetch(sec, DiskCache(tmp_path / "c.db"), limiter) == {"cik": 320193}
    assert len(sec.requests) == 2 and limiter.acquired == 2


@pytest.mark.parametrize("status", [403, 404])
def test_fetch_does_not_retry_or_cache_client_errors(tmp_path, status):
    sec, cache = FakeSec(status), DiskCache(tmp_path / "c.db")
    with pytest.raises(httpx.HTTPStatusError):
        _fetch(sec, cache, CountingLimiter())
    assert len(sec.requests) == 1
    assert cache.get("companyfacts", {"cik": "0000320193"}) is None


def test_fetch_gives_up_after_repeated_server_errors(tmp_path):
    sec = FakeSec(*[500] * 5)
    with pytest.raises(httpx.HTTPStatusError):
        _fetch(sec, DiskCache(tmp_path / "c.db"), CountingLimiter())
    assert len(sec.requests) == 5
