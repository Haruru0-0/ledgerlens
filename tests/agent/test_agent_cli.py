"""`ledgerlens ask` with the agent faked: no network, no Qdrant, no model."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from ledgerlens import cli
from ledgerlens.agent.answer import CheckedClaim
from ledgerlens.agent.graph import AgentResult, StepRecord
from ledgerlens.agent.llm import LLMError, ToolCall, ToolResult
from ledgerlens.cli_common import quota_message
from ledgerlens.config import Settings, get_settings
from ledgerlens.embed import ModelUnavailable
from ledgerlens.ratelimit import DailyQuotaExceeded
from ledgerlens.rerank import RerankQuotaExceeded

runner = CliRunner()
KEY = "test-key-12345"


@pytest.fixture(autouse=True)
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.chdir(tmp_path)
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    monkeypatch.setenv("QDRANT_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "numbers.duckdb").write_bytes(b"")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def make_result(**changes: Any) -> AgentResult:
    call = ToolCall(id="c1", name="query_financials", args={"sql": "SELECT " + "x" * 200})
    base: dict[str, Any] = {
        "question": "What was Apple's revenue in 2023?",
        "status": "answered",
        "answer": "Apple's revenue was 383.3 billion dollars [Q1].",
        "claims": [CheckedClaim(text="Revenue was 383.3 billion", sources=["Q1"], supported=True)],
        "removed": [
            CheckedClaim(
                text="Margins doubled", sources=["S1"], supported=False, problem="not in S1"
            )
        ],
        "gaps": [],
        "sources": [],
        "steps": [
            StepRecord(
                step=1,
                calls=[call, ToolCall(id="c2", name="search_reports", args={"query": "x"})],
                results=[
                    ToolResult(
                        call_id="c1",
                        name="query_financials",
                        content={"id": "Q1", "rows": [[1], [2], [3]]},
                    ),
                    ToolResult(
                        call_id="c2",
                        name="search_reports",
                        content={"results": [{"id": f"S{i}"} for i in range(1, 7)]},
                    ),
                ],
            ),
            StepRecord(
                step=2,
                calls=[ToolCall(id="c3", name="query_financials", args={"sql": "SELEC"})],
                results=[
                    ToolResult(call_id="c3", name="query_financials", content={"error": "bad sql"})
                ],
            ),
        ],
        "hit_step_cap": False,
        "llm_calls": 4,
        "cached_calls": 1,
        "input_tokens": 10,
        "output_tokens": 5,
        "seconds": 2.4,
    }
    return AgentResult(**{**base, **changes})


class FakeAgent:
    def __init__(self, result: AgentResult | Exception) -> None:
        self.result = result
        self.questions: list[str] = []

    def ask(self, question: str) -> AgentResult:
        self.questions.append(question)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def patch_agent(
    monkeypatch: pytest.MonkeyPatch, result: AgentResult | Exception | None = None
) -> dict[str, Any]:
    seen: dict[str, Any] = {}
    agent = FakeAgent(result or make_result())

    def fake_build(s: Settings, cache: object, *, rerank_fallback: bool = True) -> FakeAgent:
        seen["collection"] = s.collection
        seen["rerank_fallback"] = rerank_fallback
        return agent

    monkeypatch.setattr(cli, "build_agent", fake_build)
    seen["agent"] = agent
    return seen


def test_plain_output_has_answer_and_status_line(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = patch_agent(monkeypatch)
    out = runner.invoke(cli.app, ["ask", "What was Apple's revenue in 2023?"])
    assert out.exit_code == 0
    assert out.stdout.splitlines() == [
        "Apple's revenue was 383.3 billion dollars [Q1].",
        "",
        "Status: answered · steps 2 · LLM calls 4 (1 cached) · 2.4 s",
    ]
    assert seen["agent"].questions == ["What was Apple's revenue in 2023?"]
    assert seen["rerank_fallback"] is True


def test_collection_option_reaches_the_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = patch_agent(monkeypatch)
    out = runner.invoke(cli.app, ["ask", "q", "--collection", "other_coll"])
    assert out.exit_code == 0
    assert seen["collection"] == "other_coll"


def test_json_prints_only_the_result(monkeypatch: pytest.MonkeyPatch) -> None:
    result = make_result()
    patch_agent(monkeypatch, result)
    out = runner.invoke(cli.app, ["ask", "q", "--json"])
    assert out.exit_code == 0
    assert AgentResult.model_validate_json(out.stdout) == result


def test_show_steps_lists_calls_results_and_removed_claims(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_agent(monkeypatch)
    out = runner.invoke(cli.app, ["ask", "q", "--show-steps"])
    assert out.exit_code == 0
    lines = out.stdout.splitlines()
    assert any(line.startswith("Step 1") for line in lines)
    sql = next(line for line in lines if "query_financials" in line and "SELECT" in line)
    assert len(sql.strip()) <= 120
    assert any(line.strip() == "Q1: 3 rows" for line in lines)
    assert any(line.strip() == "S1-S6" for line in lines)
    assert any(line.strip() == "error: bad sql" for line in lines)
    assert any("Margins doubled" in line for line in lines)
    assert any("not in S1" in line for line in lines)
    assert out.stdout.index("Status: answered") < out.stdout.index("Step 1")


def test_show_steps_without_removed_claims_prints_no_removed_section(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_agent(monkeypatch, make_result(removed=[]))
    out = runner.invoke(cli.app, ["ask", "q", "--show-steps"])
    assert "Removed" not in out.stdout


def test_missing_key_exits_2(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY")
    get_settings.cache_clear()
    patch_agent(monkeypatch)
    out = runner.invoke(cli.app, ["ask", "q"])
    assert out.exit_code == 2
    assert (
        "GEMINI_API_KEY is not set. Add it to .env (a free key comes from Google AI Studio)."
        in out.output
    )


def test_missing_numbers_database_exits_1(monkeypatch: pytest.MonkeyPatch) -> None:
    (Path("data") / "numbers.duckdb").unlink()
    seen = patch_agent(monkeypatch)
    out = runner.invoke(cli.app, ["ask", "q"])
    assert out.exit_code == 1
    assert "No numbers database. Run `ledgerlens load-numbers` first." in out.output
    assert "Traceback" not in out.output
    assert seen["agent"].questions == []


def test_daily_quota_message(monkeypatch: pytest.MonkeyPatch) -> None:
    error = DailyQuotaExceeded(f"gemini_llm:{get_settings().agent_model}")
    patch_agent(monkeypatch, error)
    out = runner.invoke(cli.app, ["ask", "q"])
    assert out.exit_code == 1
    assert quota_message(get_settings(), error) in out.output
    assert "AGENT_PER_DAY" in out.output
    assert "Traceback" not in out.output


def test_embedding_quota_message_names_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_agent(monkeypatch, DailyQuotaExceeded("gemini"))
    out = runner.invoke(cli.app, ["ask", "q"])
    assert out.exit_code == 1
    assert "EMBED_PER_DAY" in out.output
    assert "AGENT_PER_DAY" not in out.output
    assert get_settings().agent_model not in out.output


def test_quota_message_text() -> None:
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    agent = DailyQuotaExceeded(f"gemini_llm:{s.agent_model}")
    assert quota_message(s, agent) == (
        f"The daily limit for {s.agent_model} is used up (AGENT_PER_DAY={s.agent_per_day} here, "
        "or Google's own cap). It resets at midnight Pacific time. Finished calls are cached, "
        "so asking again costs nothing for them."
    )
    assert quota_message(s, DailyQuotaExceeded("gemini")) == (
        f"The daily limit for Gemini embeddings is used up (EMBED_PER_DAY={s.embed_per_day} "
        "here, or Google's own cap). It resets at midnight Pacific time."
    )
    assert quota_message(s, DailyQuotaExceeded("other")) == (
        "The daily limit for other is used up."
    )


@pytest.mark.parametrize(
    "error",
    [
        LLMError("Gemini refused the request: bad"),
        ModelUnavailable("The local model is missing."),
        RerankQuotaExceeded("Cohere trial limit reached"),
    ],
)
def test_other_errors_print_their_message(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    patch_agent(monkeypatch, error)
    out = runner.invoke(cli.app, ["ask", "q"])
    assert out.exit_code == 1
    assert str(error) in out.output
    assert "Traceback" not in out.output


def test_network_error_is_plain_and_hides_the_key(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_agent(monkeypatch, httpx.ConnectError(f"cannot connect, key={KEY}"))
    out = runner.invoke(cli.app, ["ask", "q"])
    assert out.exit_code == 1
    assert "network" in out.output.lower()
    assert KEY not in out.output
    assert "Traceback" not in out.output


def test_qdrant_down_gives_message(monkeypatch: pytest.MonkeyPatch) -> None:
    from qdrant_client.http.exceptions import ResponseHandlingException

    patch_agent(monkeypatch, ResponseHandlingException(ConnectionError("refused")))
    out = runner.invoke(cli.app, ["ask", "q"])
    assert out.exit_code == 1
    assert "Cannot reach Qdrant" in out.output
    assert "Traceback" not in out.output


class OddError(Exception):
    """Stands for a library error outside the handled types."""


@pytest.mark.parametrize(
    "error",
    [
        ValueError(f"bad thing with key={KEY}"),
        OddError(f"odd, key={KEY}"),
        FileNotFoundError(2, "No such file", "C:/Users/someone/secret.json"),
    ],
)
def test_unexpected_errors_are_short_and_hide_secrets(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    patch_agent(monkeypatch, error)
    out = runner.invoke(cli.app, ["ask", "q"])
    assert out.exit_code == 1
    assert "Something went wrong" in out.output
    assert KEY not in out.output
    assert "secret.json" not in out.output
    assert "Traceback" not in out.output


@pytest.mark.parametrize("question", ["", "   ", "\n"])
def test_empty_question_is_refused_before_building(
    monkeypatch: pytest.MonkeyPatch, question: str
) -> None:
    seen = patch_agent(monkeypatch)
    out = runner.invoke(cli.app, ["ask", question])
    assert out.exit_code == 2
    assert "Give a question to ask." in out.output
    assert "agent" in seen and seen["agent"].questions == []
    assert "collection" not in seen  # build_agent was never called
