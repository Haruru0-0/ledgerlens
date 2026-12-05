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

    Rate limiting (429) and server errors are retried; every attempt counts against
    `limiter`. Other HTTP errors raise `httpx.HTTPStatusError`.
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


def extract_facts(
    companyfacts: dict[str, Any], company: Company, metrics: list[MetricDef], years: range
) -> list[FactRow]:
    """Return one row per metric and fiscal year, taken from 10-K filings.

    The first of the metric's tags with a value for the year wins. A metric without
    a value gets a row with `value=None`.
    """
    gaap = companyfacts.get("facts", {}).get("us-gaap", {})
    rows = []
    for metric in metrics:
        tags = metric.overrides.get(company.ticker, metric.tags)
        by_tag = [(tag, _annual_entries(gaap, tag, metric)) for tag in tags]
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
            "xbrl_tag VARCHAR, PRIMARY KEY (ticker, fiscal_year, metric))"
        )
        con.execute(
            "CREATE OR REPLACE TABLE metrics (metric VARCHAR, description VARCHAR, unit VARCHAR)"
        )
        # `executemany` rejects an empty list.
        if rows:
            con.executemany(
                "INSERT INTO facts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [astuple(row) for row in rows],
            )
        if metrics:
            con.executemany(
                "INSERT INTO metrics VALUES (?, ?, ?)",
                [(m.name, m.description, m.unit) for m in metrics],
            )
        con.commit()


def _annual_entries(gaap: dict[str, Any], tag: str, metric: MetricDef) -> dict[int, dict[str, Any]]:
    """Return the entry of `tag` to use for each fiscal year that has one.

    The latest period end wins, which passes over interim balances; among entries for
    that date, the latest filed one wins, so restatements replace original figures.
    """
    chosen: dict[int, dict[str, Any]] = {}
    for entry in gaap.get(tag, {}).get("units", {}).get(metric.unit, []):
        if entry.get("form") != "10-K" or not _matches_kind(entry, metric):
            continue
        year = fiscal_year_of(date.fromisoformat(entry["end"]))
        best = chosen.get(year)
        # ISO dates sort as strings.
        if best is None or (entry["end"], entry["filed"]) > (best["end"], best["filed"]):
            chosen[year] = entry
    return chosen


def _matches_kind(entry: dict[str, Any], metric: MetricDef) -> bool:
    start = entry.get("start")
    if metric.kind == "instant":
        return start is None
    if start is None:
        return False
    return (date.fromisoformat(entry["end"]) - date.fromisoformat(start)).days in _ANNUAL_DAYS


def _is_retryable(error: Exception) -> bool:
    if not isinstance(error, httpx.HTTPStatusError):
        return False
    status = error.response.status_code
    return status == 429 or 500 <= status < 600
