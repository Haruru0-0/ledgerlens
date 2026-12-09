"""Shared agent test fixtures: a scripted language model and a small facts database."""

from collections.abc import Callable
from datetime import date
from pathlib import Path

import pytest

from ledgerlens.agent.llm import LLMRequest, LLMResponse, Message
from ledgerlens.config import MetricDef
from ledgerlens.numbers.facts import FactRow, load_facts_duckdb


class ScriptedLLM:
    """Returns the scripted messages in order and records every request."""

    model = "scripted"

    def __init__(self, responses: list[Message]) -> None:
        self.responses = list(responses)
        self.requests: list[LLMRequest] = []

    def generate(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        if not self.responses:
            pytest.fail(f"ScriptedLLM ran out of responses after {len(self.requests) - 1}")
        return LLMResponse(
            message=self.responses.pop(0), finish_reason="STOP", input_tokens=0, output_tokens=0
        )


@pytest.fixture
def scripted_llm() -> Callable[[list[Message]], ScriptedLLM]:
    return ScriptedLLM


FACTS_METRICS = [
    MetricDef(
        name="revenue",
        description="Total revenue for the fiscal year",
        kind="duration",
        unit="USD",
        tags=["Revenues"],
    ),
    MetricDef(
        name="rnd_expense",
        description="Research and development expense",
        kind="duration",
        unit="USD",
        tags=["ResearchAndDevelopmentExpense"],
    ),
]


def _row(
    ticker: str, year: int, metric: str, value: float | None, note: str | None = None
) -> FactRow:
    company = {"AAPL": "Apple Inc.", "MSFT": "Microsoft Corp"}[ticker]
    year_end = {
        ("AAPL", 2020): date(2020, 9, 26),
        ("AAPL", 2021): date(2021, 9, 25),
        ("MSFT", 2020): date(2020, 6, 30),
        ("MSFT", 2021): date(2021, 6, 30),
    }[(ticker, year)]
    return FactRow(
        ticker=ticker,
        company=company,
        fiscal_year=year,
        fiscal_year_end=year_end,
        metric=metric,
        value=value,
        unit="USD",
        source_accession=None if value is None else f"0000-{ticker}-{year}",
        xbrl_tag=None if value is None else "Revenues",
        note=note,
    )


FACTS_ROWS = [
    _row("AAPL", 2020, "revenue", 274_515_000_000.0),
    _row("AAPL", 2021, "revenue", 365_817_000_000.0),
    _row("AAPL", 2020, "rnd_expense", 18_752_000_000.0),
    _row("AAPL", 2021, "rnd_expense", None),  # not reported
    _row("MSFT", 2020, "revenue", 143_015_000_000.0),
    _row("MSFT", 2021, "revenue", 168_088_000_000.0, note="includes a one-off item"),
    _row("MSFT", 2020, "rnd_expense", 19_269_000_000.0),
    _row("MSFT", 2021, "rnd_expense", 20_716_000_000.0),
]


@pytest.fixture
def facts_db(tmp_path: Path) -> Path:
    """A temp DuckDB with 2 companies x 2 years x 2 metrics: one NULL, one note."""
    db_path = tmp_path / "numbers.duckdb"
    load_facts_duckdb(FACTS_ROWS, FACTS_METRICS, db_path)
    return db_path
