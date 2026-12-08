"""Read-only SQL over the `facts` table, and the metric catalog the agent reads first.

The SQL comes from a language model, so it is treated as untrusted. It must parse to
exactly one SELECT. It runs on a read-only connection that cannot touch files outside
the database, install or load extensions, or change settings, with a row limit, a
timeout and caps on the size of the result. Error messages carry no local folder paths,
so they are safe to give back to the model.
"""

import json
import math
import re
import threading
from dataclasses import dataclass
from datetime import date, datetime, time
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb
from duckdb.sqltypes import DuckDBPyType

MAX_CELL_CHARS = 500  # longer text cells are cut and end with "…"
MAX_RESULT_CHARS = 20_000  # rows stop before the result's JSON passes this
MAX_COLUMNS = 100
MAX_COLUMN_NAME_CHARS = 100  # longer column names are cut and end with "…"

# Column types returned as they are; every other type (text, lists, structs, blobs...)
# is cast to text and cut to MAX_CELL_CHARS + 1 characters inside DuckDB.
_SCALAR_TYPES = {
    "boolean",
    "tinyint",
    "smallint",
    "integer",
    "bigint",
    "hugeint",
    "utinyint",
    "usmallint",
    "uinteger",
    "ubigint",
    "uhugeint",
    "float",
    "double",
    "decimal",
    "date",
    "time",
    "time with time zone",
    "timestamp",
    "timestamp_s",
    "timestamp_ms",
    "timestamp_ns",
    "timestamp with time zone",
    "interval",
    "uuid",
}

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
    truncated: bool  # rows were left out or cells were cut


def run_select(db_path: Path, sql: str, *, row_limit: int, timeout_s: float) -> SqlResult:
    """Run one SELECT on the database at `db_path` and return a small, JSON-able result.

    At most `row_limit` rows, `MAX_COLUMNS` columns and about `MAX_RESULT_CHARS` of JSON
    come back; text and nested cells are cut to `MAX_CELL_CHARS` inside DuckDB, so huge
    values are never turned into Python objects. `truncated` says whether anything was
    left out or cut.
    """
    if row_limit < 1:
        raise ValueError("row_limit must be at least 1")
    if not (math.isfinite(timeout_s) and timeout_s > 0):
        raise ValueError("timeout_s must be a finite number above 0")
    try:
        statements = duckdb.extract_statements(sql)
    except duckdb.Error as e:
        raise SqlError(_scrub(str(e), db_path)) from e
    if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
        raise SqlRefused("only one SELECT statement is allowed")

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
            # The relation API wraps the query without pasting its text into new SQL.
            relation = con.sql(sql)
            names = list(relation.columns)
            if len(names) > MAX_COLUMNS:
                raise SqlError(
                    f"the query returns {len(names)} columns; select at most {MAX_COLUMNS}"
                )
            columns = [_cut(_scrub(name, db_path), MAX_COLUMN_NAME_CHARS) for name in names]
            size = len(json.dumps({"columns": columns, "rows": []}))
            if size > MAX_RESULT_CHARS:
                raise SqlError("the column names are too long; use shorter aliases")
            capped = relation.project(
                ", ".join(_capped(i + 1, t) for i, t in enumerate(relation.types))
            )
            fetched = capped.limit(row_limit + 1).fetchall()
        finally:
            # Stop the timer before the connection is closed; join waits for an
            # interrupt that is already running.
            timer.cancel()
            timer.join()
    except duckdb.Error as e:
        if isinstance(e, duckdb.InterruptException) or timed_out.is_set():
            raise SqlTimeout(f"the query took longer than {timeout_s:g} s and was stopped") from e
        raise SqlError(_scrub(str(e), db_path)) from e
    finally:
        con.close()

    truncated = len(fetched) > row_limit or any(len(c) > MAX_COLUMN_NAME_CHARS for c in columns)
    rows: list[list[Any]] = []
    for raw in fetched[:row_limit]:
        row = []
        for value in raw:
            if isinstance(value, str):
                # e.g. duckdb_databases() would show the database's full path
                cut = _cut(_scrub(value, db_path), MAX_CELL_CHARS)
                truncated = truncated or len(cut) > MAX_CELL_CHARS
                value = cut
            row.append(_cell(value))
        row_size = len(json.dumps(row)) + (1 if rows else 0)  # plus a comma
        if size + row_size > MAX_RESULT_CHARS:
            truncated = True
            break
        rows.append(row)
        size += row_size
    return SqlResult(columns=columns, rows=rows, truncated=truncated)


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
        raise SqlError(_scrub(str(e), db_path)) from e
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
            f"the numbers database {db_path.name} does not exist; run `ledgerlens load-numbers`"
        )
    try:
        return duckdb.connect(str(db_path), read_only=True, config=_CONFIG)
    except duckdb.Error as e:
        raise SqlError(_scrub(str(e), db_path)) from e


def _capped(position: int, column_type: DuckDBPyType) -> str:
    """Return the projection of column `position` (1-based) with its size capped."""
    if column_type.id in _SCALAR_TYPES:
        return f"#{position}"
    return f"left(CAST(#{position} AS VARCHAR), {MAX_CELL_CHARS + 1})"


def _cut(text: str, limit: int) -> str:
    """Return `text`, or its first `limit` characters and "…" if it is longer."""
    return text if len(text) <= limit else text[:limit] + "…"


def _scrub(message: str, db_path: Path) -> str:
    """Replace local folder paths in `message`: the database becomes its file name."""
    replacements = [(db_path.resolve(), db_path.name), (db_path, db_path.name)]
    replacements += [(db_path.resolve().parent, "."), (Path.home(), "~")]
    for path, short in replacements:
        if str(path) in (".", ""):
            continue
        # Windows paths: any case, either slash.
        parts = re.split(r"[\\/]+", str(path))
        # Not followed by more of a name: home `C:\Users\bob` must not match `C:\Users\bobby`.
        pattern = r"[\\/]+".join(re.escape(part) for part in parts) + r"(?![\w-])"
        literal = short.replace("\\", "\\\\")  # a plain replacement, not a template
        message = re.sub(pattern, literal, message, flags=re.IGNORECASE)
    return message


def _cell(value: Any) -> Any:
    """Return `value` as something `json.dumps` accepts."""
    if isinstance(value, Decimal):
        value = float(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None  # strict JSON has no NaN
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, datetime | date | time):
        return value.isoformat()
    return str(value)  # INTERVAL, UUID
