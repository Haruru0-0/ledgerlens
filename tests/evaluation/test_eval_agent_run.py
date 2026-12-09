"""Tests of `ledgerlens agent-run` with a fake agent: no network, no Qdrant, no model."""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from ragprobe.questions import Question, save_questions
from typer.testing import CliRunner

from ledgerlens import cli
from ledgerlens.agent.graph import AgentResult
from ledgerlens.agent.llm import LLMError
from ledgerlens.cli_common import quota_message
from ledgerlens.config import Settings, get_settings
from ledgerlens.evaluation import cli as eval_cli
from ledgerlens.evaluation.agent_run import (
    AgentRunRecord,
    agent_config,
    load_records,
    run_agent,
    summary,
)
from ledgerlens.ratelimit import DailyQuotaExceeded
from ledgerlens.rerank import RerankQuotaExceeded

runner = CliRunner()
SECRET = "sk-secret-key-98765"
CFG = "config-1"


def make_result(question: str = "q", **changes: Any) -> AgentResult:
    base: dict[str, Any] = {
        "question": question,
        "status": "answered",
        "answer": "An answer [Q1].",
        "claims": [],
        "removed": [],
        "gaps": [],
        "sources": [],
        "steps": [],
        "hit_step_cap": False,
        "llm_calls": 3,
        "cached_calls": 0,
        "input_tokens": 1,
        "output_tokens": 1,
        "seconds": 1.0,
    }
    return AgentResult(**{**base, **changes})


class FakeAgent:
    """Answers each question, or raises what `script` holds for it (by call number)."""

    system = "The fake system prompt."

    def __init__(self, script: dict[int, Exception] | None = None) -> None:
        self.script = script or {}
        self.asked: list[str] = []

    def ask(self, question: str) -> AgentResult:
        self.asked.append(question)
        error = self.script.get(len(self.asked))
        if error:
            raise error
        return make_result(question)


def make_questions(n: int = 3, dev_ids: tuple[int, ...] = (1,)) -> list[Question]:
    return [
        Question(
            id=f"q{i}",
            type="unanswerable",
            question=f"Question number {i}?",
            reviewed=True,
            dev=i in dev_ids,
        )
        for i in range(1, n + 1)
    ]


def lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def echo_to(sink: list[str]) -> Any:
    return sink.append


def test_three_questions_three_lines_and_summary(tmp_path: Path) -> None:
    out = tmp_path / "r.jsonl"
    agent = FakeAgent()
    records = run_agent(make_questions(), agent, "m1", out, echo_to([]), config=CFG)
    assert len(records) == 3
    assert [x["id"] for x in lines(out)] == ["q1", "q2", "q3"]
    text = summary(records)
    assert "answered: 3" in text
    assert "unanswerable: 3" in text
    assert "Mean LLM calls: 3.0" in text
    assert "Errors: 0" in text


def test_rerun_asks_nothing(tmp_path: Path) -> None:
    out = tmp_path / "r.jsonl"
    run_agent(make_questions(), FakeAgent(), "m1", out, echo_to([]), config=CFG)
    again = FakeAgent()
    records = run_agent(make_questions(), again, "m1", out, echo_to([]), config=CFG)
    assert again.asked == []
    assert len(records) == 3
    assert len(lines(out)) == 3


def test_changed_question_text_or_model_runs_again(tmp_path: Path) -> None:
    out = tmp_path / "r.jsonl"
    run_agent(make_questions(1), FakeAgent(), "m1", out, echo_to([]), config=CFG)
    other_model = FakeAgent()
    run_agent(make_questions(1), other_model, "m2", out, echo_to([]), config=CFG)
    assert len(other_model.asked) == 1
    edited = [make_questions(1)[0].model_copy(update={"question": "Reworded?"})]
    reworded = FakeAgent()
    run_agent(edited, reworded, "m2", out, echo_to([]), config=CFG)
    assert reworded.asked == ["Reworded?"]
    assert load_records(out)["q1"].question == "Reworded?"


def test_changed_config_runs_again(tmp_path: Path) -> None:
    out = tmp_path / "r.jsonl"
    run_agent(make_questions(1), FakeAgent(), "m1", out, echo_to([]), config="a")
    same = FakeAgent()
    run_agent(make_questions(1), same, "m1", out, echo_to([]), config="a")
    assert same.asked == []
    changed = FakeAgent()
    run_agent(make_questions(1), changed, "m1", out, echo_to([]), config="b")
    assert changed.asked == ["Question number 1?"]
    assert load_records(out)["q1"].config == "b"


def test_old_record_without_config_runs_again(tmp_path: Path) -> None:
    out = tmp_path / "r.jsonl"
    record = AgentRunRecord(id="q1", type="unanswerable", question="Question number 1?", model="m1")
    old = record.model_copy(update={"result": make_result()}).model_dump(
        mode="json", exclude={"config"}
    )
    out.write_text(json.dumps(old) + "\n", encoding="utf-8")
    assert load_records(out)["q1"].config == ""
    agent = FakeAgent()
    run_agent(make_questions(1), agent, "m1", out, echo_to([]), config=CFG)
    assert agent.asked == ["Question number 1?"]


def test_skipped_record_takes_the_current_type(tmp_path: Path) -> None:
    out = tmp_path / "r.jsonl"
    run_agent(make_questions(1), FakeAgent(), "m1", out, echo_to([]), config=CFG)
    retyped = [make_questions(1)[0].model_copy(update={"type": "text"})]
    again = FakeAgent()
    records = run_agent(retyped, again, "m1", out, echo_to([]), config=CFG)
    assert again.asked == []
    assert records[0].type == "text"
    assert "text: 1" in summary(records)


def test_quota_on_question_two_stops_then_resumes(tmp_path: Path) -> None:
    from ledgerlens.evaluation.agent_run import RunStopped

    out = tmp_path / "r.jsonl"
    agent = FakeAgent({2: DailyQuotaExceeded("used up")})
    with pytest.raises(RunStopped) as stopped:
        run_agent(make_questions(), agent, "m1", out, echo_to([]), config=CFG)
    assert (stopped.value.done, stopped.value.total) == (1, 3)
    assert [x["id"] for x in lines(out)] == ["q1"]
    resumed = FakeAgent()
    run_agent(make_questions(), resumed, "m1", out, echo_to([]), config=CFG)
    assert resumed.asked == ["Question number 2?", "Question number 3?"]
    assert [x["id"] for x in lines(out)] == ["q1", "q2", "q3"]


def test_llm_error_line_is_written_and_retried(tmp_path: Path) -> None:
    out = tmp_path / "r.jsonl"
    agent = FakeAgent({2: LLMError("The model refused.")})
    records = run_agent(make_questions(), agent, "m1", out, echo_to([]), config=CFG)
    assert len(agent.asked) == 3
    assert lines(out)[1]["error"] == "The model refused."
    assert lines(out)[1]["result"] is None
    assert "Errors: 1" in summary(records)
    retry = FakeAgent()
    records = run_agent(make_questions(), retry, "m1", out, echo_to([]), config=CFG)
    assert retry.asked == ["Question number 2?"]
    assert "Errors: 0" in summary(records)
    assert load_records(out)["q2"].result is not None
    assert len(lines(out)) == 4  # the newest line wins; nothing is rewritten


def test_cut_off_last_line_is_ignored_and_not_glued(tmp_path: Path) -> None:
    out = tmp_path / "r.jsonl"
    run_agent(make_questions(1), FakeAgent(), "m1", out, echo_to([]), config=CFG)
    with out.open("a", encoding="utf-8") as f:
        f.write('{"id": "q2", "type": "unans')
    agent = FakeAgent()
    run_agent(make_questions(2), agent, "m1", out, echo_to([]), config=CFG)
    assert agent.asked == ["Question number 2?"]
    assert load_records(out)["q2"].result is not None


def test_summary_of_nothing_does_not_crash() -> None:
    assert "Questions: 0" in summary([])
    only_error = AgentRunRecord(id="a", type="text", question="q", model="m", error="x")
    assert "Errors: 1" in summary([only_error])


def test_summary_counts_flags() -> None:
    result = make_result(hit_step_cap=True, rewrites=2, flagged_documents=1, status="incomplete")
    record = AgentRunRecord(id="a", type="text", question="q", model="m", result=result)
    text = summary([record])
    assert "incomplete: 1" in text
    assert "Hit the step cap: 1" in text
    assert "Rewrites: 2" in text
    assert "Flagged documents: 1" in text


# ---- the command ----


@pytest.fixture(autouse=True)
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.chdir(tmp_path)
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    monkeypatch.setenv("QDRANT_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("GEMINI_API_KEY", SECRET)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "numbers.duckdb").write_bytes(b"")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def patch_agent(monkeypatch: pytest.MonkeyPatch, agent: Any) -> dict[str, Any]:
    seen: dict[str, Any] = {}

    def fake_build(s: Settings, cache: object, *, rerank_fallback: bool = True) -> Any:
        seen["rerank_fallback"] = rerank_fallback
        return agent

    monkeypatch.setattr(eval_cli, "build_agent", fake_build)
    return seen


def save(tmp_path: Path, questions: list[Question]) -> Path:
    path = tmp_path / "q.jsonl"
    save_questions(path, questions)
    return path


def invoke(path: Path, *args: str) -> Any:
    return runner.invoke(cli.app, ["agent-run", "--questions", str(path), *args])


def test_command_runs_all_and_prints_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = FakeAgent()
    seen = patch_agent(monkeypatch, agent)
    result = invoke(save(tmp_path, make_questions()))
    assert result.exit_code == 0, result.output
    assert len(agent.asked) == 3
    assert "answered: 3" in result.stdout
    assert seen["rerank_fallback"] is False
    assert len(lines(tmp_path / "eval" / "agent" / "all.jsonl")) == 3


def test_dev_picks_dev_questions_and_dev_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = FakeAgent()
    patch_agent(monkeypatch, agent)
    result = invoke(save(tmp_path, make_questions()), "--dev")
    assert result.exit_code == 0, result.output
    assert agent.asked == ["Question number 1?"]
    assert (tmp_path / "eval" / "agent" / "dev.jsonl").exists()
    assert not (tmp_path / "eval" / "agent" / "all.jsonl").exists()


def test_limit_asks_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    agent = FakeAgent()
    patch_agent(monkeypatch, agent)
    out = tmp_path / "o.jsonl"
    result = invoke(save(tmp_path, make_questions()), "--limit", "1", "--out", str(out))
    assert result.exit_code == 0, result.output
    assert len(agent.asked) == 1
    assert len(lines(out)) == 1


def test_only_reviewed_questions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    qs = make_questions(2)
    qs[0] = qs[0].model_copy(update={"reviewed": False})
    agent = FakeAgent()
    patch_agent(monkeypatch, agent)
    result = invoke(save(tmp_path, qs))
    assert result.exit_code == 0
    assert agent.asked == ["Question number 2?"]


def test_no_approved_questions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    qs = [q.model_copy(update={"reviewed": False}) for q in make_questions(2)]
    patch_agent(monkeypatch, FakeAgent())
    result = invoke(save(tmp_path, qs))
    assert result.exit_code == 1
    assert "No approved questions" in result.output


def test_quota_stop_message_and_exit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    error = DailyQuotaExceeded(f"gemini_llm:{get_settings().agent_model}")
    patch_agent(monkeypatch, FakeAgent({2: error}))
    result = invoke(save(tmp_path, make_questions()))
    assert result.exit_code == 1
    assert quota_message(get_settings(), error) in result.output
    assert "AGENT_PER_DAY" in result.output
    assert "1 of 3 done; run again after the reset." in result.output
    assert "Traceback" not in result.output
    assert len(lines(tmp_path / "eval" / "agent" / "all.jsonl")) == 1


def test_embedding_quota_stop_names_embeddings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    patch_agent(monkeypatch, FakeAgent({1: DailyQuotaExceeded("gemini")}))
    result = invoke(save(tmp_path, make_questions()))
    assert result.exit_code == 1
    assert "EMBED_PER_DAY" in result.output
    assert "AGENT_PER_DAY" not in result.output
    assert "0 of 3 done" in result.output


def test_rerank_quota_stops_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    patch_agent(monkeypatch, FakeAgent({1: RerankQuotaExceeded("Cohere limit reached.")}))
    result = invoke(save(tmp_path, make_questions()))
    assert result.exit_code == 1
    assert "Cohere limit reached." in result.output
    assert "0 of 3 done" in result.output


def test_missing_database_and_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    patch_agent(monkeypatch, FakeAgent())
    path = save(tmp_path, make_questions())
    (tmp_path / "data" / "numbers.duckdb").unlink()
    result = invoke(path)
    assert result.exit_code == 1
    assert "load-numbers" in result.output
    monkeypatch.delenv("GEMINI_API_KEY")
    get_settings.cache_clear()
    result = invoke(path)
    assert result.exit_code == 2
    assert "GEMINI_API_KEY is not set" in result.output


def test_unexpected_error_hides_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    patch_agent(monkeypatch, FakeAgent({1: RuntimeError(f"boom {SECRET} C:\\Users\\x")}))
    result = invoke(save(tmp_path, make_questions()))
    assert result.exit_code == 1
    assert SECRET not in result.output
    assert "C:\\Users" not in result.output
    assert "Traceback" not in result.output
    assert "Something went wrong" in result.output


# ---- the config fingerprint ----


@pytest.mark.parametrize(
    "change",
    [
        {"agent_max_steps": 4},
        {"agent_search_k": 3},
        {"agent_max_rewrites": 0},
        {"agent_search_candidates": 10},
        {"sql_row_limit": 5},
        {"cohere_api_key": "a-cohere-key"},
        {"cohere_model": "rerank-other"},
        {"local_embed_model": "other/model"},
        {"agent_max_output_tokens": 100},
    ],
)
def test_config_fingerprint_changes_with_settings(change: dict[str, Any]) -> None:
    s = get_settings()
    base = agent_config(s, "prompt")
    if "cohere_model" in change:
        s = s.model_copy(update={"cohere_api_key": "a-cohere-key"})
        base = agent_config(s, "prompt")
    assert agent_config(s.model_copy(update=change), "prompt") != base


def test_config_fingerprint_changes_with_prompt_and_claim_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s = get_settings()
    base = agent_config(s, "prompt")
    assert agent_config(s, "prompt") == base
    assert agent_config(s, "other prompt") != base
    from ledgerlens.evaluation import agent_run

    monkeypatch.setattr(agent_run, "CLAIM_CHECK_VERSION", agent_run.CLAIM_CHECK_VERSION + 1)
    assert agent_config(s, "prompt") != base


def test_config_fingerprint_changes_with_tool_text_and_loop_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ledgerlens.agent import prompts, tools

    s = get_settings()
    base = agent_config(s, "prompt")
    changes = [
        (tools._SPECS[0], "description", tools._SPECS[0].description + " More."),
        (tools._SUBMIT_SPEC, "description", tools._SUBMIT_SPEC.description + " More."),
        (prompts, "NUDGE", prompts.NUDGE + " Now."),
        (prompts, "FINAL_CALL", prompts.FINAL_CALL + " Now."),
    ]
    for target, name, value in changes:
        with monkeypatch.context() as m:
            m.setattr(target, name, value)
            assert agent_config(s, "prompt") != base, name
        assert agent_config(s, "prompt") == base


def test_config_fingerprint_holds_no_key() -> None:
    s = get_settings().model_copy(update={"cohere_api_key": "a-cohere-key"})
    config = agent_config(s, "prompt")
    assert SECRET not in config
    assert "a-cohere-key" not in config


def test_command_writes_the_fingerprint_and_skips_on_rerun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    patch_agent(monkeypatch, FakeAgent())
    path = save(tmp_path, make_questions(1))
    assert invoke(path).exit_code == 0
    out = tmp_path / "eval" / "agent" / "all.jsonl"
    assert lines(out)[0]["config"] == agent_config(get_settings(), FakeAgent.system)
    again = FakeAgent()
    patch_agent(monkeypatch, again)
    assert invoke(path).exit_code == 0
    assert again.asked == []
    monkeypatch.setenv("AGENT_MAX_STEPS", "3")
    get_settings.cache_clear()
    changed = FakeAgent()
    patch_agent(monkeypatch, changed)
    assert invoke(path).exit_code == 0
    assert changed.asked == ["Question number 1?"]
