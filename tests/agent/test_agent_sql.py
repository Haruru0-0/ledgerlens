import time
from pathlib import Path

import duckdb
import pytest

from ledgerlens.agent.sql import SqlError, SqlRefused, SqlTimeout, catalog, run_select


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
