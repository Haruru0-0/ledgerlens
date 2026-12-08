"""Extract key metrics from SEC XBRL company facts and load them into DuckDB."""

import time
from collections.abc import Callable
from dataclasses import astuple, dataclass
from datetime import date
from pathlib import Path
from typing import Any

import duckdb
import httpx

from ledgerlens.cache import DiskCache
from ledgerlens.config import Company, MetricDef
from ledgerlens.models import fiscal_year_of
from ledgerlens.ratelimit import RateLimiter, with_retry

_COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
_ANNUAL_DAYS = range(350, 381)  # span of a 52/53-week or calendar year


@dataclass(frozen=True)
class FactRow:
    ticker: str
    company: str
    fiscal_year: int
    fiscal_year_end: date | None
    metric: str
    value: float | None  # None if not reported; never a stand-in 0
    unit: str
    source_accession: str | None
    xbrl_tag: str | None
    note: str | None = None  # why the figure is not comparable; only on a reported value


def fetch_companyfacts(
    cik: str,
    user_agent: str,
    limiter: RateLimiter,
    cache: DiskCache,
    *,
    transport: httpx.BaseTransport | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Return the XBRL company facts of `cik` from the cache or from SEC.

    Transport errors, rate limiting (429) and server errors are retried; every attempt
    counts against `limiter`. Other HTTP errors raise `httpx.HTTPStatusError`.
    """
    key = {"cik": f"{cik:0>10}"}
    cached: dict[str, Any] | None = cache.get("companyfacts", key)
    if cached is not None:
        return cached

    with httpx.Client(
        headers={"User-Agent": user_agent}, timeout=60, transport=transport
    ) as client:

        def get() -> dict[str, Any]:
            limiter.acquire()
            response = client.get(_COMPANYFACTS_URL.format(**key))
            response.raise_for_status()
            facts: dict[str, Any] = response.json()
            return facts

        facts = with_retry(get, is_retryable=_is_retryable, sleep=sleep)
    cache.set("companyfacts", key, facts)
    return facts


def merge_companyfacts(parts: list[dict[str, Any]]) -> dict[str, Any]:
    """Combine the us-gaap facts of several CIKs of one company, for `extract_facts`."""
    merged: dict[str, Any] = {}  # tag -> {"units": {unit: entries}}
    for part in parts:
        for tag, concept in part.get("facts", {}).get("us-gaap", {}).items():
            units = merged.setdefault(tag, {"units": {}})["units"]
            for unit, entries in concept.get("units", {}).items():
                units.setdefault(unit, []).extend(entries)
    return {"facts": {"us-gaap": merged}}


def extract_facts(
    companyfacts: dict[str, Any], company: Company, metrics: list[MetricDef], years: range
) -> list[FactRow]:
    """Return one row per metric and fiscal year, taken from 10-K filings.

    Only figures for the period ending on the company's fiscal year end count. The first
    of the metric's tags with such a value for the year wins. A metric without one, and
    every metric of a year whose end no 10-K shows, gets a row with `value=None`.
    A row with a value gets the metric's note for the company and year, if any.
    """
    gaap = companyfacts.get("facts", {}).get("us-gaap", {})
    year_ends = _fiscal_year_ends(gaap)
    rows = []
    for metric in metrics:
        tags = metric.overrides.get(company.ticker, metric.tags)
        notes = metric.notes.get(company.ticker, {})
        by_tag = [(tag, _year_end_entries(gaap, tag, metric, year_ends)) for tag in tags]
        for year in years:
            tag, entry = next(
                ((tag, entries[year]) for tag, entries in by_tag if year in entries),
                (None, None),
            )
            rows.append(
                FactRow(
                    ticker=company.ticker,
                    company=company.name,
                    fiscal_year=year,
                    fiscal_year_end=None if entry is None else date.fromisoformat(entry["end"]),
                    metric=metric.name,
                    value=None if entry is None else float(entry["val"]),
                    unit=metric.unit,
                    source_accession=None if entry is None else entry["accn"],
                    xbrl_tag=tag,
                    note=None if entry is None else notes.get(year),
                )
            )
    return rows


def load_facts_duckdb(rows: list[FactRow], metrics: list[MetricDef], db_path: Path) -> None:
    """Create or replace the `facts` and `metrics` tables of the database at `db_path`.

    Both are replaced in one transaction: if loading fails, the old tables remain.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    # Closing the connection rolls back a transaction that was not committed.
    with duckdb.connect(str(db_path)) as con:
        con.begin()
        con.execute(
            "CREATE OR REPLACE TABLE facts ("
            "ticker VARCHAR, company VARCHAR, fiscal_year INTEGER, fiscal_year_end DATE, "
            "metric VARCHAR, value DOUBLE, unit VARCHAR, source_accession VARCHAR, "
            "xbrl_tag VARCHAR, note VARCHAR, PRIMARY KEY (ticker, fiscal_year, metric))"
        )
        con.execute(
            "CREATE OR REPLACE TABLE metrics (metric VARCHAR, description VARCHAR, unit VARCHAR)"
        )
        # `executemany` rejects an empty list.
        if rows:
            con.executemany(
                "INSERT INTO facts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [astuple(row) for row in rows],
            )
        if metrics:
            con.executemany(
                "INSERT INTO metrics VALUES (?, ?, ?)",
                [(m.name, m.description, m.unit) for m in metrics],
            )
        con.commit()


def _fiscal_year_ends(gaap: dict[str, Any]) -> dict[int, str]:
    """Return the end date of each fiscal year that a 10-K reports on.

    A filing's period end is the latest end of its annual figures, whatever the tag;
    earlier ones are comparatives. If filings disagree on a year, the latest filed wins.
    """
    periods: dict[str, tuple[str, str]] = {}  # accession -> (filed, period end)
    for concept in gaap.values():
        for entries in concept.get("units", {}).values():
            for entry in entries:
                if entry.get("form") != "10-K" or not _is_annual(entry):
                    continue
                best = periods.get(entry["accn"])
                if best is None or entry["end"] > best[1]:  # ISO dates sort as strings
                    periods[entry["accn"]] = (entry["filed"], entry["end"])
    # In filing order, so that later filings overwrite earlier ones.
    return {fiscal_year_of(date.fromisoformat(end)): end for _, end in sorted(periods.values())}


def _year_end_entries(
    gaap: dict[str, Any], tag: str, metric: MetricDef, year_ends: dict[int, str]
) -> dict[int, dict[str, Any]]:
    """Return the entry of `tag` to use for each fiscal year that has one.

    The period must end exactly on the year end, which rules out interim balances and
    balances dated shortly after it. The latest filed entry wins, so restatements
    replace original figures.
    """
    chosen: dict[int, dict[str, Any]] = {}
    for entry in gaap.get(tag, {}).get("units", {}).get(metric.unit, []):
        if entry.get("form") != "10-K" or not _matches_kind(entry, metric):
            continue
        year = fiscal_year_of(date.fromisoformat(entry["end"]))
        if entry["end"] != year_ends.get(year):
            continue
        best = chosen.get(year)
        if best is None or entry["filed"] > best["filed"]:
            chosen[year] = entry
    return chosen


def _matches_kind(entry: dict[str, Any], metric: MetricDef) -> bool:
    if metric.kind == "instant":
        return entry.get("start") is None
    return _is_annual(entry)


def _is_annual(entry: dict[str, Any]) -> bool:
    start = entry.get("start")
    if start is None:
        return False
    return (date.fromisoformat(entry["end"]) - date.fromisoformat(start)).days in _ANNUAL_DAYS


def _is_retryable(error: Exception) -> bool:
    if isinstance(error, httpx.TransportError):  # timeouts, connection failures
        return True
    if not isinstance(error, httpx.HTTPStatusError):
        return False
    status = error.response.status_code
    return status == 429 or 500 <= status < 600
