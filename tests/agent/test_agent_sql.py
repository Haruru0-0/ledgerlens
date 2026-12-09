import json
import math
import time
from pathlib import Path

import duckdb
import pytest

from ledgerlens.agent.sql import (
    MAX_CELL_CHARS,
    MAX_COLUMN_NAME_CHARS,
    MAX_COLUMNS,
    MAX_RESULT_CHARS,
    SqlError,
    SqlRefused,
    SqlTimeout,
    catalog,
    run_select,
)


def _count(db_path: Path) -> int:
    with duckdb.connect(str(db_path), read_only=True) as con:
        row = con.execute("SELECT count(*) FROM facts").fetchone()
    assert row is not None
    return int(row[0])


def test_select_returns_rows(facts_db: Path) -> None:
    result = run_select(
        facts_db,
        "SELECT ticker, fiscal_year, value FROM facts WHERE metric = 'revenue' "
        "ORDER BY ticker, fiscal_year",
        row_limit=50,
        timeout_s=5,
    )
    assert result.columns == ["ticker", "fiscal_year", "value"]
    assert result.rows == [
        ["AAPL", 2020, 274_515_000_000.0],
        ["AAPL", 2021, 365_817_000_000.0],
        ["MSFT", 2020, 143_015_000_000.0],
        ["MSFT", 2021, 168_088_000_000.0],
    ]
    assert result.truncated is False


def test_null_is_none_and_cells_are_json_able(facts_db: Path) -> None:
    result = run_select(
        facts_db,
        "SELECT value, fiscal_year_end, CAST(1.5 AS DECIMAL(10, 2)) AS d FROM facts "
        "WHERE ticker = 'AAPL' AND fiscal_year = 2021 AND metric = 'rnd_expense'",
        row_limit=50,
        timeout_s=5,
    )
    assert result.rows == [[None, "2021-09-25", 1.5]]
    assert isinstance(result.rows[0][2], float)


def test_with_select_is_allowed(facts_db: Path) -> None:
    result = run_select(
        facts_db,
        "WITH r AS (SELECT * FROM facts WHERE metric = 'revenue') SELECT count(*) AS n FROM r",
        row_limit=50,
        timeout_s=5,
    )
    assert result.rows == [[4]]


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM facts",
        "SELECT 1; DROP TABLE facts",
        "ATTACH 'x.db'",
        "COPY facts TO 'x.csv'",
        "PRAGMA version",
        "SET threads = 1",
        "INSTALL httpfs",
        "LOAD httpfs",
        "",
    ],
)
def test_refuses_anything_but_one_select(facts_db: Path, sql: str) -> None:
    with pytest.raises(SqlRefused, match="only one SELECT statement is allowed"):
        run_select(facts_db, sql, row_limit=50, timeout_s=5)
    assert _count(facts_db) == 8


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM read_csv('x.csv')",
        "SELECT * FROM 'x.csv'",
        "SELECT * FROM glob('*')",
    ],
)
def test_no_file_access(
    facts_db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sql: str
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "x.csv").write_text("a\n1\n")
    with pytest.raises(SqlError):
        run_select(facts_db, sql, row_limit=50, timeout_s=5)
    assert _count(facts_db) == 8


def test_row_limit_truncates(facts_db: Path) -> None:
    result = run_select(facts_db, "SELECT * FROM facts", row_limit=3, timeout_s=5)
    assert len(result.rows) == 3
    assert result.truncated is True


def test_row_limit_exact_is_not_truncated(facts_db: Path) -> None:
    result = run_select(facts_db, "SELECT * FROM facts LIMIT 3", row_limit=3, timeout_s=5)
    assert len(result.rows) == 3
    assert result.truncated is False


def test_slow_query_times_out(facts_db: Path) -> None:
    start = time.monotonic()
    with pytest.raises(SqlTimeout):
        run_select(
            facts_db,
            "SELECT sum(a.range * b.range) FROM range(100000000) a, range(1000) b",
            row_limit=50,
            timeout_s=0.2,
        )
    assert time.monotonic() - start < 5


def test_unknown_column_names_it(facts_db: Path) -> None:
    with pytest.raises(SqlError, match="revenue_usd"):
        run_select(facts_db, "SELECT revenue_usd FROM facts", row_limit=50, timeout_s=5)


def test_missing_database_says_load_numbers(tmp_path: Path) -> None:
    with pytest.raises(SqlError, match="load-numbers"):
        run_select(tmp_path / "none.duckdb", "SELECT 1", row_limit=50, timeout_s=5)
    with pytest.raises(SqlError, match="load-numbers"):
        catalog(tmp_path / "none.duckdb")
    assert not (tmp_path / "none.duckdb").exists()


def test_catalog(facts_db: Path) -> None:
    cat = catalog(facts_db)
    assert cat["table"] == (
        "facts(ticker, company, fiscal_year, fiscal_year_end, metric, value, unit, "
        "source_accession, xbrl_tag, note)"
    )
    assert cat["companies"] == [
        {
            "ticker": "AAPL",
            "company": "Apple Inc.",
            "fiscal_year_ends": {"2020": "2020-09-26", "2021": "2021-09-25"},
        },
        {
            "ticker": "MSFT",
            "company": "Microsoft Corp",
            "fiscal_year_ends": {"2020": "2020-06-30", "2021": "2021-06-30"},
        },
    ]
    assert cat["fiscal_years"] == [2020, 2021]
    assert cat["metrics"] == [
        {"metric": "revenue", "description": "Total revenue for the fiscal year", "unit": "USD"},
        {
            "metric": "rnd_expense",
            "description": "Research and development expense",
            "unit": "USD",
        },
    ]
    assert cat["not_reported"] == [
        {"ticker": "AAPL", "metric": "rnd_expense", "fiscal_years": [2021]}
    ]
    assert cat["notes"] == [
        {
            "ticker": "MSFT",
            "metric": "revenue",
            "fiscal_year": 2021,
            "note": "includes a one-off item",
        }
    ]
    rules = " ".join(cat["rules"])
    assert "NULL" in rules and "not reported" in rules
    assert "USD" in rules and "millions" in rules
    assert "year-end" in rules or "year end" in rules
    assert "note" in rules


def test_memory_is_bounded(facts_db: Path) -> None:
    with pytest.raises(SqlError, match="(?i)memory"):
        run_select(
            facts_db,
            "SELECT length(string_agg(repeat('x', 1000000), '')) FROM range(2000)",
            row_limit=50,
            timeout_s=10,
        )


def _json_size(columns: list[str], rows: list[list[object]]) -> int:
    return len(json.dumps({"columns": columns, "rows": rows}, allow_nan=False))


def test_long_string_cell_is_cut_fast(facts_db: Path) -> None:
    start = time.monotonic()
    result = run_select(facts_db, "SELECT repeat('x', 100000000) AS s", row_limit=50, timeout_s=5)
    assert time.monotonic() - start < 3
    assert result.truncated is True
    assert result.rows[0][0] == "x" * MAX_CELL_CHARS + "…"


def test_huge_list_cell_is_cut_fast(facts_db: Path) -> None:
    # A loose bound: the point is that the cell is cut inside DuckDB, not in Python.
    # A tight timeout made this fail on a busy machine.
    start = time.monotonic()
    result = run_select(
        facts_db, "SELECT list(range) AS l FROM range(10000000)", row_limit=50, timeout_s=10
    )
    assert time.monotonic() - start < 10
    assert result.truncated is True
    assert isinstance(result.rows[0][0], str)
    assert len(result.rows[0][0]) == MAX_CELL_CHARS + 1
    assert _json_size(result.columns, result.rows) <= MAX_RESULT_CHARS


def test_result_json_is_capped(facts_db: Path) -> None:
    result = run_select(
        facts_db, "SELECT repeat('y', 400) AS s FROM range(1000)", row_limit=1000, timeout_s=5
    )
    assert result.truncated is True
    assert 0 < len(result.rows) < 1000
    assert _json_size(result.columns, result.rows) <= MAX_RESULT_CHARS


def test_too_many_columns_is_an_error(facts_db: Path) -> None:
    columns = ", ".join(f"{i} AS c{i}" for i in range(MAX_COLUMNS + 1))
    with pytest.raises(SqlError, match="columns"):
        run_select(facts_db, f"SELECT {columns}", row_limit=50, timeout_s=5)


@pytest.mark.parametrize("timeout_s", [0, -1, math.nan, math.inf])
def test_timeout_must_be_finite_and_positive(facts_db: Path, timeout_s: float) -> None:
    with pytest.raises(ValueError, match="timeout_s") as info:
        run_select(facts_db, "SELECT 1", row_limit=50, timeout_s=timeout_s)
    assert not isinstance(info.value, SqlError)


def test_nan_and_inf_become_none(facts_db: Path) -> None:
    result = run_select(
        facts_db,
        "SELECT 'nan'::DOUBLE, 'inf'::DOUBLE, '-inf'::FLOAT, 1.5::DOUBLE",
        row_limit=50,
        timeout_s=5,
    )
    assert result.rows == [[None, None, None, 1.5]]


def test_errors_hide_local_paths(facts_db: Path) -> None:
    with pytest.raises(SqlError) as info:
        run_select(facts_db, f"SELECT * FROM read_csv('{facts_db}')", row_limit=50, timeout_s=5)
    message = str(info.value)
    assert str(facts_db.parent) not in message
    assert facts_db.name in message
    with pytest.raises(SqlError) as info:
        run_select(facts_db.parent / "none.duckdb", "SELECT 1", row_limit=50, timeout_s=5)
    assert str(facts_db.parent) not in str(info.value)
    assert "none.duckdb" in str(info.value)


def test_errors_hide_the_home_folder(facts_db: Path) -> None:
    with pytest.raises(SqlError) as info:
        run_select(facts_db, "SELECT * FROM duckdb_secrets()", row_limit=50, timeout_s=5)
    assert str(Path.home()) not in str(info.value)


def test_scrub_matches_any_slash_and_case(facts_db: Path) -> None:
    from ledgerlens.agent.sql import _scrub

    db = facts_db.resolve().as_posix().upper()
    home = Path.home().as_posix()
    scrubbed = _scrub(f"cannot open {db} or {home}/x", facts_db)
    assert scrubbed == f"cannot open {facts_db.name} or ~/x"


def test_long_column_name_is_cut(facts_db: Path) -> None:
    alias = "y" * 100_000
    result = run_select(facts_db, f'SELECT 1 AS "{alias}"', row_limit=50, timeout_s=5)
    assert result.columns == ["y" * MAX_COLUMN_NAME_CHARS + "…"]
    assert result.rows == [[1]]
    assert result.truncated is True
    assert _json_size(result.columns, result.rows) <= MAX_RESULT_CHARS


def test_many_long_column_names_stay_in_budget(facts_db: Path) -> None:
    columns = ", ".join(f'{i} AS "{i:03d}{"z" * 900}"' for i in range(MAX_COLUMNS))
    result = run_select(facts_db, f"SELECT {columns}", row_limit=50, timeout_s=5)
    assert len(result.columns) == MAX_COLUMNS
    assert all(len(name) == MAX_COLUMN_NAME_CHARS + 1 for name in result.columns)
    assert _json_size(result.columns, result.rows) <= MAX_RESULT_CHARS


def test_header_over_budget_is_an_error(facts_db: Path) -> None:
    # Each "é" is 6 characters of JSON, so 100 cut names are about 60,000 characters.
    columns = ", ".join(f'{i} AS "{i:03d}{"é" * 900}"' for i in range(MAX_COLUMNS))
    with pytest.raises(SqlError, match="column names"):
        run_select(facts_db, f"SELECT {columns}", row_limit=50, timeout_s=5)


def test_cells_hide_the_database_path(facts_db: Path) -> None:
    result = run_select(
        facts_db,
        "SELECT path FROM duckdb_databases() WHERE database_name = current_database()",
        row_limit=50,
        timeout_s=5,
    )
    assert result.rows == [[facts_db.name]]
    settings = run_select(
        facts_db,
        "SELECT value FROM duckdb_settings() WHERE name = 'allowed_paths'",
        row_limit=50,
        timeout_s=5,
    )
    text = json.dumps(settings.rows)
    assert str(facts_db.parent) not in text and str(Path.home()) not in text
    assert facts_db.parent.as_posix() not in text and Path.home().as_posix() not in text


def test_scrub_does_not_cut_into_a_longer_folder_name(facts_db: Path) -> None:
    from ledgerlens.agent.sql import _scrub

    other = f"{Path.home()}x"
    assert _scrub(f"see {other}", facts_db) == f"see {other}"
