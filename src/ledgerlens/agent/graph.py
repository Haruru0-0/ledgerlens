"""The agent loop: a small LangGraph graph over the language model and the toolbox.

    START -> agent -> (route) -> tools  -> agent
                              -> nudge  -> agent
                              -> finish -> END

The model gets `max_steps` steps of tool calls. A step is one turn of tool calls, or
one nudge after a turn with no call. After the last step it is asked once more, with
only `submit_answer` and the call forced. Its answer is checked against the evidence
before it is shown (see `answer.py`). Running out of quota (`DailyQuotaExceeded`), a
refused request (`LLMError`) and the toolbox's own errors propagate out of `ask`.

The same cached model replies give the same result, apart from the time and the
count of cached calls, so an interrupted evaluation run can be resumed.
"""

import time
from collections.abc import Callable
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ValidationError

from ledgerlens.agent.answer import (
    NO_EVIDENCE,
    CheckedClaim,
    SubmittedAnswer,
    check_claims,
    check_gaps,
    render,
)
from ledgerlens.agent.evidence import CalcSource, ChunkSource, Source
from ledgerlens.agent.llm import LLM, GeminiLLM, LLMRequest, Message, ToolCall, ToolResult
from ledgerlens.agent.prompts import FINAL_CALL, NUDGE, system_prompt
from ledgerlens.agent.search import SearchTool, build_agent_retriever
from ledgerlens.agent.tools import SUBMIT_ANSWER, Toolbox
from ledgerlens.cache import DiskCache
from ledgerlens.config import Settings, load_companies

NUMBERS_DB = "numbers.duckdb"


class StepRecord(BaseModel):
    step: int
    calls: list[ToolCall]
    results: list[ToolResult]


class AgentResult(BaseModel):
    question: str
    status: Literal["answered", "no_evidence", "incomplete"]
    answer: str
    claims: list[CheckedClaim]
    removed: list[CheckedClaim]
    gaps: list[str]
    sources: list[Source]
    steps: list[StepRecord]
    hit_step_cap: bool
    rewrites: int = 0
    flagged_documents: int = 0
    llm_calls: int
    cached_calls: int
    input_tokens: int
    output_tokens: int
    seconds: float


class _State(TypedDict):
    messages: list[Message]  # the conversation sent to the model
    reply: Message | None  # the model's latest reply, even one not sent back
    steps: int
    nudged: bool
    forced: bool  # the last request was the forced final call
    step_records: list[StepRecord]
    llm_calls: int
    cached_calls: int
    input_tokens: int
    output_tokens: int
    submitted: SubmittedAnswer | None


_Route = Literal["tools", "nudge", "retry", "finish"]


def _submit_call(reply: Message | None) -> ToolCall | None:
    """The first `submit_answer` call of the reply, if it has one."""
    if reply is None:
        return None
    return next((c for c in reply.tool_calls if c.name == SUBMIT_ANSWER), None)


def _parse_submit(call: ToolCall) -> tuple[SubmittedAnswer | None, str | None]:
    """The submitted answer, or a short reason it is unusable (never the model's own text)."""
    try:
        return SubmittedAnswer.model_validate(call.args), None
    except ValidationError as e:
        places = sorted(
            {".".join(str(p) for p in err["loc"][:2]) or "arguments" for err in e.errors()}
        )
        return None, (
            f"{SUBMIT_ANSWER} was not valid (problem with: {', '.join(places)}). "
            'Send "claims" as a list of objects {"text": ..., "sources": ["S1", "Q1"]} '
            'and "gaps" as a list of strings, then call it again.'
        )


def _has_content(message: Message) -> bool:
    """Whether the reply holds text or calls. An empty turn (no candidates, a malformed
    call, a safety stop, only thoughts) is not sent back: Gemini refuses a turn with no
    parts, and a thought alone adds nothing."""
    return bool(message.text or message.tool_calls)


class Agent:
    """Answers one question at a time with the model, a fresh toolbox and checked claims."""

    def __init__(
        self,
        llm: LLM,
        make_toolbox: Callable[[], Toolbox],
        system: str,
        *,
        max_steps: int,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.llm = llm
        self.make_toolbox = make_toolbox
        self.system = system
        self.max_steps = max_steps
        self.clock = clock

    def ask(self, question: str) -> AgentResult:
        start = self.clock()
        toolbox = self.make_toolbox()
        initial: _State = {
            "messages": [Message(role="user", text=question)],
            "reply": None,
            "steps": 0,
            "nudged": False,
            "forced": False,
            "step_records": [],
            "llm_calls": 0,
            "cached_calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "submitted": None,
        }
        graph = self._graph(toolbox)
        # Each step takes two graph steps (agent, then tools or nudge); then the forced
        # call and finish. The limit is never reached; it only guards against a bug.
        final: _State = graph.invoke(initial, {"recursion_limit": 3 * self.max_steps + 10})
        return self._result(question, final, toolbox, self.clock() - start)

    def _graph(self, toolbox: Toolbox) -> Any:
        max_steps = self.max_steps

        def agent(state: _State) -> dict[str, Any]:
            messages = list(state["messages"])
            forced = state["steps"] >= max_steps
            if forced:
                messages.append(Message(role="user", text=FINAL_CALL))
                request = LLMRequest(
                    system=self.system,
                    messages=messages,
                    tools=[toolbox.submit_spec],
                    force_tool=SUBMIT_ANSWER,
                )
            else:
                request = LLMRequest(
                    system=self.system,
                    messages=messages,
                    tools=[*toolbox.specs, toolbox.submit_spec],
                )
            response = self.llm.generate(request)
            reply = response.message
            if _has_content(reply):
                messages.append(reply)
            return {
                "messages": messages,
                "reply": reply,
                "forced": forced,
                "llm_calls": state["llm_calls"] + 1,
                "cached_calls": state["cached_calls"] + int(response.cached),
                "input_tokens": state["input_tokens"] + response.input_tokens,
                "output_tokens": state["output_tokens"] + response.output_tokens,
            }

        def route(state: _State) -> _Route:
            reply = state["reply"]
            tool_calls = reply.tool_calls if reply is not None else []
            if state["forced"]:
                return "finish"  # the last call: whatever came back ends the run
            if tool_calls and all(c.name == SUBMIT_ANSWER for c in tool_calls):
                call = _submit_call(reply)
                assert call is not None
                if _parse_submit(call)[0] is None and state["steps"] < max_steps:
                    return "retry"  # unreadable arguments: tell the model, once per step
                return "finish"
            if tool_calls:
                return "tools"  # a submit among other calls gets an error result
            if not state["nudged"] and state["steps"] < max_steps:
                return "nudge"
            return "finish"

        def nudge(state: _State) -> dict[str, Any]:
            return {
                "messages": [*state["messages"], Message(role="user", text=NUDGE)],
                "nudged": True,
                "steps": state["steps"] + 1,
            }

        def retry(state: _State) -> dict[str, Any]:
            reply = state["reply"]
            assert reply is not None
            call = _submit_call(reply)
            assert call is not None
            _, reason = _parse_submit(call)
            results = [
                ToolResult(call_id=c.id, name=c.name, content={"error": reason})
                for c in reply.tool_calls
            ]
            step = state["steps"] + 1
            record = StepRecord(step=step, calls=list(reply.tool_calls), results=results)
            return {
                "messages": [*state["messages"], Message(role="tool", tool_results=results)],
                "steps": step,
                "step_records": [*state["step_records"], record],
            }

        def tools(state: _State) -> dict[str, Any]:
            reply = state["reply"]
            assert reply is not None
            results = toolbox.run_step(reply.tool_calls)
            step = state["steps"] + 1
            record = StepRecord(step=step, calls=list(reply.tool_calls), results=results)
            return {
                "messages": [*state["messages"], Message(role="tool", tool_results=results)],
                "steps": step,
                "step_records": [*state["step_records"], record],
            }

        def finish(state: _State) -> dict[str, Any]:
            call = _submit_call(state["reply"])
            # Unreadable arguments on the last turn count as no answer.
            return {"submitted": _parse_submit(call)[0] if call is not None else None}

        builder = StateGraph(_State)
        builder.add_node("agent", agent)
        builder.add_node("tools", tools)
        builder.add_node("nudge", nudge)
        builder.add_node("retry", retry)
        builder.add_node("finish", finish)
        builder.add_edge(START, "agent")
        builder.add_conditional_edges("agent", route, ["tools", "nudge", "retry", "finish"])
        builder.add_edge("tools", "agent")
        builder.add_edge("nudge", "agent")
        builder.add_edge("retry", "agent")
        builder.add_edge("finish", END)
        return builder.compile()

    def _result(
        self, question: str, state: _State, toolbox: Toolbox, seconds: float
    ) -> AgentResult:
        evidence = toolbox.evidence
        found = evidence.all()
        # A calculation alone is not evidence: its numbers may come from memory.
        looked_up = [s for s in found if not isinstance(s, CalcSource)]
        submitted = state["submitted"]
        claims: list[CheckedClaim] = []
        removed: list[CheckedClaim] = []
        gaps: list[str] = []
        sources: list[Source] = []
        if submitted is None:
            status: Literal["answered", "no_evidence", "incomplete"] = "incomplete"
            answer = (
                f"I could not finish within {self.max_steps} steps."
                if state["forced"]
                else "I could not produce a usable answer."
            )
            if not looked_up:
                answer += f" {NO_EVIDENCE}"
        else:
            checked = check_claims(submitted, evidence)
            claims = [c for c in checked if c.supported]
            removed = [c for c in checked if not c.supported]
            gaps = check_gaps(submitted.gaps)
            answer, sources = render(checked, gaps, evidence)
            status = "answered" if claims else "no_evidence"
        return AgentResult(
            question=question,
            status=status,
            answer=answer,
            claims=claims,
            removed=removed,
            gaps=gaps,
            sources=sources,
            steps=state["step_records"],
            hit_step_cap=state["forced"],
            flagged_documents=sum(1 for s in found if isinstance(s, ChunkSource) and s.flagged),
            llm_calls=state["llm_calls"],
            cached_calls=state["cached_calls"],
            input_tokens=state["input_tokens"],
            output_tokens=state["output_tokens"],
            seconds=seconds,
            rewrites=toolbox.search.rewrites,
        )


def build_agent(s: Settings, cache: DiskCache, *, rerank_fallback: bool = True) -> Agent:
    """The agent with Gemini, the hybrid retriever and the numbers database.

    Raises `FileNotFoundError` before building anything if the numbers database is
    missing. With `rerank_fallback=False` a used-up Cohere quota stops the run rather
    than switching to the hybrid order (see `build_agent_retriever`).
    """
    db_path = s.data_dir / NUMBERS_DB
    if not db_path.is_file():
        raise FileNotFoundError("No numbers database. Run `ledgerlens load-numbers` first.")
    llm = GeminiLLM.from_settings(s, cache)
    retriever = build_agent_retriever(s, cache, rerank_fallback=rerank_fallback)
    companies, years = load_companies()

    def make_toolbox() -> Toolbox:
        search = SearchTool(
            retriever,
            companies,
            years,
            k=s.agent_search_k,
            candidates=s.agent_search_candidates,
            max_rewrites=s.agent_max_rewrites,
        )
        return Toolbox(search, db_path, row_limit=s.sql_row_limit, timeout_s=s.sql_timeout_s)

    system = system_prompt(
        companies, years, max_steps=s.agent_max_steps, max_rewrites=s.agent_max_rewrites
    )
    return Agent(llm, make_toolbox, system, max_steps=s.agent_max_steps)
