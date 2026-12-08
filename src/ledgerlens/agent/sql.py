"""Read-only SQL over the `facts` table, and the metric catalog the agent reads first.

The SQL comes from a language model, so it is treated as untrusted. It must parse to
exactly one SELECT. It runs on a read-only connection that cannot touch files outside
the database, install or load extensions, or change settings, with a row limit and a
timeout. Every error message is safe to give back to the model.
"""

import threading
import uuid
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb

_TABLE = (
    "facts(ticker, company, fiscal_year, fiscal_year_end, metric, value, unit, "
    "source_accession, xbrl_tag, note)"
)

_RULES = [
    "Values are in the unit shown (USD is plain US dollars, not millions or thousands).",
    "NULL means the company did not report the metric that year: say 'not reported', not 0.",
    "Fiscal years are each company's own; their year-end dates differ between companies.",
    "A figure with a note is not comparable with the company's other years.",
]

# Locked, so that no statement can turn file access, extension loading or the
# memory limit back on or off.
_CONFIG: dict[str, str | bool | int | float | list[str]] = {
    "enable_external_access": False,
    "autoinstall_known_extensions": False,
    "autoload_known_extensions": False,
    # Bounds what one query can use; no spilling to a temp folder on disk.
    "memory_limit": "512MB",
    "temp_directory": "",
    "lock_configuration": True,
}


class SqlError(ValueError):
    """The query failed; the message goes back to the model."""


class SqlRefused(SqlError):
    """The SQL is not exactly one SELECT statement."""


class SqlTimeout(SqlError):
    """The query ran longer than allowed."""


@dataclass(frozen=True)
class SqlResult:
    columns: list[str]
    rows: list[list[Any]]  # JSON-able cells; NULL is None
    truncated: bool  # more rows matched than `row_limit`


def run_select(db_path: Path, sql: str, *, row_limit: int, timeout_s: float) -> SqlResult:
    """Run one SELECT on the database at `db_path` and return at most `row_limit` rows."""
    try:
        statements = duckdb.extract_statements(sql)
    except duckdb.Error as e:
        raise SqlError(str(e)) from e
    if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
        raise SqlRefused("only one SELECT statement is allowed")
    if row_limit < 1:
        raise ValueError("row_limit must be at least 1")

    con = _connect(db_path)
    timed_out = threading.Event()

    def interrupt() -> None:
        timed_out.set()
        con.interrupt()

    timer = threading.Timer(timeout_s, interrupt)
    timer.daemon = True
    try:
        timer.start()
        try:
            cursor = con.execute(sql)
            columns = [d[0] for d in cursor.description or []]
            fetched = cursor.fetchmany(row_limit + 1)
        finally:
            # Stop the timer before the connection is closed; join waits for an
            # interrupt that is already running.
            timer.cancel()
            timer.join()
    except duckdb.Error as e:
        if isinstance(e, duckdb.InterruptException) or timed_out.is_set():
            raise SqlTimeout(f"the query took longer than {timeout_s:g} s and was stopped") from e
        raise SqlError(str(e)) from e
    finally:
        con.close()

    rows = [[_cell(value) for value in row] for row in fetched[:row_limit]]
    return SqlResult(columns=columns, rows=rows, truncated=len(fetched) > row_limit)


def catalog(db_path: Path) -> dict[str, Any]:
    """Describe the `facts` table: companies, years, metrics, gaps, notes and rules."""
    con = _connect(db_path)
    try:
        year_ends: dict[tuple[str, str], dict[str, str]] = {}
        for ticker, company, year, end in con.execute(
            "SELECT ticker, any_value(company), fiscal_year, max(fiscal_year_end) "
            "FROM facts GROUP BY ticker, fiscal_year ORDER BY ticker, fiscal_year"
        ).fetchall():
            ends = year_ends.setdefault((ticker, company), {})
            if end is not None:
                ends[str(year)] = end.isoformat()
        fiscal_years = [
            year
            for (year,) in con.execute(
                "SELECT DISTINCT fiscal_year FROM facts ORDER BY fiscal_year"
            ).fetchall()
        ]
        metrics = [
            {"metric": metric, "description": description, "unit": unit}
            for metric, description, unit in con.execute(
                "SELECT metric, description, unit FROM metrics ORDER BY metric"
            ).fetchall()
        ]
        not_reported = [
            {"ticker": ticker, "metric": metric, "fiscal_years": years}
            for ticker, metric, years in con.execute(
                "SELECT ticker, metric, list(fiscal_year ORDER BY fiscal_year) FROM facts "
                "WHERE value IS NULL GROUP BY ticker, metric ORDER BY ticker, metric"
            ).fetchall()
        ]
        notes = [
            {"ticker": ticker, "metric": metric, "fiscal_year": year, "note": note}
            for ticker, metric, year, note in con.execute(
                "SELECT ticker, metric, fiscal_year, note FROM facts "
                "WHERE note IS NOT NULL ORDER BY ticker, metric, fiscal_year"
            ).fetchall()
        ]
    except duckdb.Error as e:
        raise SqlError(str(e)) from e
    finally:
        con.close()
    return {
        "table": _TABLE,
        "companies": [
            {"ticker": ticker, "company": company, "fiscal_year_ends": ends}
            for (ticker, company), ends in year_ends.items()
        ],
        "fiscal_years": fiscal_years,
        "metrics": metrics,
        "not_reported": not_reported,
        "notes": notes,
        "rules": list(_RULES),
    }


def _connect(db_path: Path) -> duckdb.DuckDBPyConnection:
    # Checked first: DuckDB would create a missing file (and refuses read-only anyway).
    if not db_path.is_file():
        raise SqlError(
            f"the numbers database {db_path} does not exist; run `ledgerlens load-numbers`"
        )
    try:
        return duckdb.connect(str(db_path), read_only=True, config=_CONFIG)
    except duckdb.Error as e:
        raise SqlError(str(e)) from e


def _cell(value: Any) -> Any:
    """Return `value` as something `json.dumps` accepts."""
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, datetime | date | time):
        return value.isoformat()
    if isinstance(value, timedelta | uuid.UUID):
        return str(value)
    if isinstance(value, bytes):
        return value.hex()
    if isinstance(value, list | tuple):
        return [_cell(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _cell(v) for k, v in value.items()}
    return str(value)
