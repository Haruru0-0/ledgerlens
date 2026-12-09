import json
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from google.genai import errors, types

from ledgerlens.agent import llm
from ledgerlens.agent.llm import (
    GeminiLLM,
    LLMError,
    LLMRequest,
    Message,
    ToolCall,
    ToolResult,
    ToolSpec,
)
from ledgerlens.cache import DiskCache
from ledgerlens.config import Settings
from ledgerlens.ratelimit import DailyQuotaExceeded, RateLimiter

MODEL = "test-model"
KEY = "placeholder-secret-key"


def call_content(signature: bytes = b"sig\x00\xff") -> types.Content:
    return types.Content(
        role="model",
        parts=[
            types.Part(
                function_call=types.FunctionCall(name="calculate", args={"expression": "1+1"}),
                thought_signature=signature,
            )
        ],
    )


def response_of(content: types.Content) -> types.GenerateContentResponse:
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=content, finish_reason=types.FinishReason.STOP)],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=11, candidates_token_count=7
        ),
    )


def api_error(code: int, message: str = "boom") -> errors.APIError:
    return errors.APIError(code, {"error": {"code": code, "message": message, "status": "X"}})


class FakeModels:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        # One entry per request: an exception is raised, a response returned, None gives
        # the default response.
        self.script: list[Exception | types.GenerateContentResponse | None] = []

    def generate_content(
        self, *, model: str, contents: list[types.Content], config: types.GenerateContentConfig
    ) -> types.GenerateContentResponse:
        self.calls.append({"model": model, "contents": contents, "config": config})
        item = self.script.pop(0) if self.script else None
        if isinstance(item, Exception):
            raise item
        return item or response_of(call_content())


class FakeClient:
    def __init__(self) -> None:
        self.models = FakeModels()

    @property
    def calls(self) -> list[dict[str, Any]]:
        return self.models.calls


def make_llm(
    client: FakeClient,
    tmp_path: Path,
    limiter: RateLimiter | None = None,
    sleep: Callable[[float], None] = lambda s: None,
) -> GeminiLLM:
    return GeminiLLM(
        client,
        MODEL,
        DiskCache(tmp_path / "cache.db"),
        limiter or RateLimiter(1000, 60, name=f"gemini_llm:{MODEL}"),
        max_output_tokens=256,
        api_key=KEY,
        sleep=sleep,
    )


CALC = ToolSpec(
    name="calculate",
    description="Evaluate arithmetic.",
    parameters={
        "type": "object",
        "properties": {"expression": {"type": "string"}},
        "required": ["expression"],
    },
)
SUBMIT = ToolSpec(
    name="submit_answer",
    description="Give the final answer.",
    parameters={"type": "object", "properties": {"answer": {"type": "string"}}},
)


def request(text: str = "What is 1+1?", **kwargs: Any) -> LLMRequest:
    return LLMRequest(
        system="You are careful.",
        messages=[Message(role="user", text=text)],
        tools=[CALC, SUBMIT],
        **kwargs,
    )


def test_a_function_call_becomes_a_tool_call(tmp_path: Path) -> None:
    fc = FakeClient()
    response = make_llm(fc, tmp_path).generate(request())
    message = response.message
    assert message.role == "model"
    assert message.tool_calls == [
        ToolCall(id="call-1-0", name="calculate", args={"expression": "1+1"})
    ]
    assert message.raw == call_content().model_dump(mode="json", exclude_none=True)
    assert response.input_tokens == 11 and response.output_tokens == 7
    assert response.finish_reason == "STOP" and response.cached is False


def test_gemini_call_ids_are_kept(tmp_path: Path) -> None:
    fc = FakeClient()
    content = types.Content(
        role="model",
        parts=[
            types.Part(text="Let me compute."),
            types.Part(function_call=types.FunctionCall(id="abc", name="calculate", args={})),
        ],
    )
    fc.models.script = [response_of(content)]
    message = make_llm(fc, tmp_path).generate(request()).message
    assert message.text == "Let me compute."
    assert [c.id for c in message.tool_calls] == ["abc"]


def test_the_request_is_converted(tmp_path: Path) -> None:
    fc = FakeClient()
    make_llm(fc, tmp_path).generate(request())
    (call,) = fc.calls
    assert call["model"] == MODEL
    assert call["contents"] == [types.Content(role="user", parts=[types.Part(text="What is 1+1?")])]
    config: types.GenerateContentConfig = call["config"]
    assert config.system_instruction == "You are careful."
    assert config.temperature == 0 and config.max_output_tokens == 256
    assert config.automatic_function_calling is not None
    assert config.automatic_function_calling.disable is True
    assert config.tools is not None
    (tool,) = config.tools
    assert tool.function_declarations == [
        types.FunctionDeclaration(
            name="calculate",
            description="Evaluate arithmetic.",
            parameters_json_schema=CALC.parameters,
        ),
        types.FunctionDeclaration(
            name="submit_answer",
            description="Give the final answer.",
            parameters_json_schema=SUBMIT.parameters,
        ),
    ]
    assert config.tool_config is None


def test_force_tool_allows_only_that_function(tmp_path: Path) -> None:
    fc = FakeClient()
    make_llm(fc, tmp_path).generate(request(force_tool="submit_answer"))
    config: types.GenerateContentConfig = fc.calls[0]["config"]
    assert config.tool_config is not None
    fcc = config.tool_config.function_calling_config
    assert fcc is not None
    assert fcc.mode == types.FunctionCallingConfigMode.ANY
    assert fcc.allowed_function_names == ["submit_answer"]


def test_a_second_identical_request_is_served_from_the_cache(tmp_path: Path) -> None:
    fc = FakeClient()
    model = make_llm(fc, tmp_path)
    first = model.generate(request())
    second = model.generate(request())
    assert len(fc.calls) == 1
    assert second.cached is True
    assert second.model_copy(update={"cached": False}) == first
    model.generate(request("What is 2+2?"))
    assert len(fc.calls) == 2


def test_a_cache_hit_uses_no_quota(tmp_path: Path) -> None:
    fc = FakeClient()
    limiter = RateLimiter(1000, 60, daily_cap=1, name=f"gemini_llm:{MODEL}")
    model = make_llm(fc, tmp_path, limiter)
    model.generate(request())
    assert model.generate(request()).cached is True
    assert len(fc.calls) == 1


def test_model_message_with_raw_is_sent_back_unchanged(tmp_path: Path) -> None:
    fc = FakeClient()
    model = make_llm(fc, tmp_path)
    first = model.generate(request())
    call = first.message.tool_calls[0]
    follow_up = LLMRequest(
        system="You are careful.",
        messages=[
            Message(role="user", text="What is 1+1?"),
            first.message,
            Message(
                role="tool",
                tool_results=[ToolResult(call_id=call.id, name=call.name, content={"value": 2})],
            ),
        ],
        tools=[CALC],
    )
    model.generate(follow_up)
    contents = fc.calls[1]["contents"]
    assert contents[1] == call_content()  # the thought signature survives
    assert contents[2] == types.Content(
        role="user",
        parts=[
            types.Part(
                function_response=types.FunctionResponse(
                    id="call-1-0", name="calculate", response={"value": 2}
                )
            )
        ],
    )


def test_a_model_message_without_raw_is_rebuilt(tmp_path: Path) -> None:
    fc = FakeClient()
    message = Message(
        role="model",
        text="Computing.",
        tool_calls=[ToolCall(id="x", name="calculate", args={"expression": "2"})],
    )
    make_llm(fc, tmp_path).generate(
        LLMRequest(system="s", messages=[Message(role="user", text="q"), message])
    )
    assert fc.calls[0]["contents"][1] == types.Content(
        role="model",
        parts=[
            types.Part(text="Computing."),
            types.Part(
                function_call=types.FunctionCall(id="x", name="calculate", args={"expression": "2"})
            ),
        ],
    )


@pytest.mark.parametrize("code", [429, 500, 503])
def test_transient_errors_are_retried(tmp_path: Path, code: int) -> None:
    fc = FakeClient()
    fc.models.script = [api_error(code), None]
    sleeps: list[float] = []
    response = make_llm(fc, tmp_path, sleep=sleeps.append).generate(request())
    assert response.message.tool_calls and len(fc.calls) == 2 and sleeps == [2.0]


def test_persistent_429_becomes_daily_quota_exceeded(tmp_path: Path) -> None:
    fc = FakeClient()
    fc.models.script = [api_error(429) for _ in range(6)]
    with pytest.raises(DailyQuotaExceeded) as caught:
        make_llm(fc, tmp_path).generate(request())
    assert caught.value.name == f"gemini_llm:{MODEL}"
    assert len(fc.calls) == 6


def test_a_limiter_at_its_daily_cap_makes_no_call(tmp_path: Path) -> None:
    fc = FakeClient()
    limiter = RateLimiter(1000, 60, daily_cap=1, name=f"gemini_llm:{MODEL}")
    limiter.acquire()
    with pytest.raises(DailyQuotaExceeded):
        make_llm(fc, tmp_path, limiter).generate(request())
    assert fc.calls == []


def test_a_refused_request_raises_llm_error_without_the_key(tmp_path: Path) -> None:
    fc = FakeClient()
    fc.models.script = [api_error(400, f"API key {KEY} is not valid for this model")]
    with pytest.raises(LLMError) as caught:
        make_llm(fc, tmp_path).generate(request())
    assert KEY not in str(caught.value)
    assert "400" in str(caught.value)
    assert len(fc.calls) == 1


def test_a_failed_request_is_not_cached(tmp_path: Path) -> None:
    fc = FakeClient()
    fc.models.script = [api_error(400)]
    model = make_llm(fc, tmp_path)
    with pytest.raises(LLMError):
        model.generate(request())
    assert model.generate(request()).cached is False


def empty_response() -> types.GenerateContentResponse:
    return types.GenerateContentResponse(candidates=[])


def thought_only_response() -> types.GenerateContentResponse:
    content = types.Content(role="model", parts=[types.Part(text="Hmm.", thought=True)])
    return response_of(content)


@pytest.mark.parametrize("reply", [empty_response, thought_only_response])
def test_a_reply_with_no_text_and_no_calls_is_not_cached(
    tmp_path: Path, reply: Callable[[], types.GenerateContentResponse]
) -> None:
    fc = FakeClient()
    fc.models.script = [reply(), None]
    model = make_llm(fc, tmp_path)
    first = model.generate(request())
    assert first.message.text is None and first.message.tool_calls == []
    second = model.generate(request())
    assert second.cached is False
    assert second.message.tool_calls
    assert len(fc.calls) == 2
    assert model.generate(request()).cached is True


def test_a_text_reply_is_cached(tmp_path: Path) -> None:
    fc = FakeClient()
    text_reply = types.Content(role="model", parts=[types.Part(text="Two.")])
    fc.models.script = [response_of(text_reply)]
    model = make_llm(fc, tmp_path)
    model.generate(request())
    assert model.generate(request()).cached is True
    assert len(fc.calls) == 1


def test_adjacent_user_turns_are_merged(tmp_path: Path) -> None:
    fc = FakeClient()
    model = make_llm(fc, tmp_path)
    first = model.generate(request())
    call = first.message.tool_calls[0]
    forced = LLMRequest(
        system="You are careful.",
        messages=[
            Message(role="user", text="What is 1+1?"),
            first.message,
            Message(
                role="tool",
                tool_results=[ToolResult(call_id=call.id, name=call.name, content={"value": 2})],
            ),
            Message(role="user", text="Answer now."),
        ],
        tools=[SUBMIT],
    )
    model.generate(forced)
    contents = fc.calls[1]["contents"]
    assert [c.role for c in contents] == ["user", "model", "user"]
    assert contents[1] == call_content()
    assert contents[2] == types.Content(
        role="user",
        parts=[
            types.Part(
                function_response=types.FunctionResponse(
                    id="call-1-0", name="calculate", response={"value": 2}
                )
            ),
            types.Part(text="Answer now."),
        ],
    )


def test_a_nudge_after_the_question_is_one_user_turn(tmp_path: Path) -> None:
    fc = FakeClient()
    nudged = LLMRequest(
        system="s",
        messages=[Message(role="user", text="q"), Message(role="user", text="Use a tool.")],
    )
    make_llm(fc, tmp_path).generate(nudged)
    assert fc.calls[0]["contents"] == [
        types.Content(role="user", parts=[types.Part(text="q"), types.Part(text="Use a tool.")])
    ]


def test_from_settings_needs_a_key(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="GEMINI_API_KEY is not set"):
        GeminiLLM.from_settings(
            Settings(_env_file=None, gemini_api_key=None), DiskCache(tmp_path / "c.db")
        )


def test_from_settings_uses_the_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fc = FakeClient()
    keys: list[str] = []

    def client(*, api_key: str) -> FakeClient:
        keys.append(api_key)
        return fc

    monkeypatch.setattr(llm.genai, "Client", client)
    monkeypatch.setattr(llm, "pacific_today", lambda: date(2000, 1, 1))
    settings = Settings(
        _env_file=None,
        gemini_api_key=KEY,
        data_dir=tmp_path / "data",
        agent_model="some-model",
        agent_per_minute=7,
        agent_per_day=1,
        agent_max_output_tokens=99,
    )
    model = GeminiLLM.from_settings(settings, DiskCache(tmp_path / "c.db"))
    assert keys == [KEY]
    assert model.model == "some-model" and model.max_output_tokens == 99
    assert model.limiter.max_calls == 7 and model.limiter.period_s == 60
    assert model.limiter.daily_cap == 1
    assert model.limiter.name == "gemini_llm:some-model"
    model.generate(request())
    with pytest.raises(DailyQuotaExceeded):
        model.generate(request("another"))
    assert len(fc.calls) == 1
    state = tmp_path / "data" / "ratelimit.json"
    assert json.loads(state.read_text(encoding="utf-8")) == {
        "gemini_llm:some-model": {"2000-01-01": 1}
    }


def test_the_scripted_llm_returns_messages_and_records_requests(
    scripted_llm: Callable[[list[Message]], Any],
) -> None:
    fake = scripted_llm([Message(role="model", text="hi")])
    response = fake.generate(request())
    assert response.message.text == "hi" and response.finish_reason == "STOP"
    assert fake.requests == [request()]
