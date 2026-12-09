"""A resumable batch run of the agent over the test questions.

One JSON line per finished question, appended and flushed at once, so a stop (quota,
Ctrl-C, a crash) loses nothing. A re-run skips the questions that already have a result
from the same question text, model and agent setup (`agent_config`).
"""

import hashlib
import json
import logging
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from statistics import fmean

from pydantic import BaseModel, ValidationError
from ragprobe.questions import Question

from ledgerlens.agent import prompts, tools
from ledgerlens.agent.graph import Agent, AgentResult
from ledgerlens.agent.llm import LLMError
from ledgerlens.config import Settings
from ledgerlens.ratelimit import DailyQuotaExceeded
from ledgerlens.rerank import RerankQuotaExceeded

log = logging.getLogger(__name__)

# Raise when the claim check or the agent's code changes what an answer would be.
CLAIM_CHECK_VERSION = 3  # 3: an unreadable submit_answer is sent back instead of ending the run


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def agent_config(s: Settings, system: str) -> str:
    """A short fingerprint of everything that shapes an answer besides the model name.

    It covers the agent's limits, the search and reranker setup, the system prompt
    text, the tool descriptions, the loop's fixed messages and the claim-check version.
    It does not cover the data (a re-indexed collection or reloaded numbers). It holds
    no key: only whether Cohere is used.
    """
    embed_model = s.local_embed_model if s.embed_provider == "local" else s.embed_model
    config = {
        "claim_check": CLAIM_CHECK_VERSION,
        "max_steps": s.agent_max_steps,
        "max_rewrites": s.agent_max_rewrites,
        "max_output_tokens": s.agent_max_output_tokens,
        "search_k": s.agent_search_k,
        "search_candidates": s.agent_search_candidates,
        "sql_row_limit": s.sql_row_limit,
        "reranker": f"cohere:{s.cohere_model}" if s.cohere_api_key else "none",
        "embed": f"{s.embed_provider}:{embed_model}",
        "collection": s.collection,
        "system_prompt": _digest(system),
        # The tool declarations and the loop's fixed messages are sent to the model too.
        "tools": _digest(json.dumps([t.model_dump(mode="json") for t in tools.tool_specs()])),
        "messages": _digest(json.dumps([prompts.NUDGE, prompts.FINAL_CALL])),
    }
    text = json.dumps(config, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


class AgentRunRecord(BaseModel):
    id: str
    type: str
    question: str
    model: str
    config: str = ""  # `agent_config` of the run; empty in lines from before it existed
    result: AgentResult | None = None
    error: str | None = None


class RunStopped(Exception):
    """The run stopped on a used-up daily limit. The finished questions are in the file."""

    def __init__(self, cause: Exception, done: int, total: int) -> None:
        super().__init__(f"{done} of {total} done")
        self.cause = cause
        self.done = done
        self.total = total


def load_records(path: Path) -> dict[str, AgentRunRecord]:
    """The newest record per question id. A line that cannot be read (a cut-off last
    line, say) is skipped, so that question simply runs again."""
    found: dict[str, AgentRunRecord] = {}
    if not path.exists():
        return found
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = AgentRunRecord.model_validate_json(line)
        except ValidationError:
            log.warning("Skipped a line of %s that cannot be read.", path)
            continue
        found[record.id] = record
    return found


def _append(path: Path, record: AgentRunRecord) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    needs_newline = path.exists() and path.stat().st_size > 0 and not _ends_with_newline(path)
    with path.open("a", encoding="utf-8") as f:
        if needs_newline:
            f.write("\n")  # a cut-off last line must not swallow the new one
        f.write(record.model_dump_json() + "\n")
        f.flush()


def _ends_with_newline(path: Path) -> bool:
    with path.open("rb") as f:
        f.seek(-1, 2)
        return f.read(1) == b"\n"


def run_agent(
    questions: list[Question],
    agent: Agent,
    model: str,
    out: Path,
    echo: Callable[[str], None],
    *,
    config: str,
) -> list[AgentRunRecord]:
    """Ask each question not yet answered; return the newest record of every question.

    A question is skipped only if its newest record has a result for the same question
    text, `model` and `config`; the skipped record takes the question's current type.

    A question with an `LLMError` gets an `error` line and the run goes on; that line is
    retried next time. A used-up daily limit (the model's or Cohere's) writes nothing for
    the question and raises `RunStopped`. Other errors propagate.
    """
    previous = load_records(out)
    total = len(questions)
    records: list[AgentRunRecord] = []
    for n, q in enumerate(questions, 1):
        old = previous.get(q.id)
        if (
            old
            and old.result
            and old.config
            and (old.question, old.model, old.config) == (q.question, model, config)
        ):
            records.append(old.model_copy(update={"type": q.type}))
            echo(f"[{n}/{total}] {q.id}: done before, skipped")
            continue
        try:
            result = agent.ask(q.question)
            record = AgentRunRecord(
                id=q.id,
                type=q.type,
                question=q.question,
                model=model,
                config=config,
                result=result,
            )
        except (DailyQuotaExceeded, RerankQuotaExceeded) as e:
            done = sum(r.result is not None for r in records)
            raise RunStopped(e, done, total) from None
        except LLMError as e:
            record = AgentRunRecord(
                id=q.id,
                type=q.type,
                question=q.question,
                model=model,
                config=config,
                error=str(e),
            )
        _append(out, record)
        records.append(record)
        status = record.result.status if record.result else f"error ({record.error})"
        echo(f"[{n}/{total}] {q.id}: {status}")
    return records


def _by(counter: Counter[str]) -> str:
    return ", ".join(f"{k}: {v}" for k, v in sorted(counter.items())) or "none"


def summary(records: list[AgentRunRecord]) -> str:
    results = [r.result for r in records if r.result]
    errors = sum(r.error is not None and r.result is None for r in records)
    lines = [
        f"Questions: {len(records)}",
        "By status: " + _by(Counter(x.status for x in results)),
        "By type: " + _by(Counter(r.type for r in records)),
    ]
    if results:
        lines += [
            f"Mean LLM calls: {fmean(x.llm_calls for x in results):.1f}",
            f"Mean steps: {fmean(len(x.steps) for x in results):.1f}",
        ]
    else:
        lines += ["Mean LLM calls: n/a", "Mean steps: n/a"]
    lines += [
        f"Hit the step cap: {sum(x.hit_step_cap for x in results)}",
        f"Rewrites: {sum(x.rewrites for x in results)}",
        f"Removed claims: {sum(len(x.removed) for x in results)}",
        f"Flagged documents: {sum(x.flagged_documents for x in results)}",
        f"Errors: {errors}",
    ]
    return "\n".join(lines)
