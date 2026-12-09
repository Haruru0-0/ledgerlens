"""A provider-neutral chat interface for the agent, and its cached, rate-limited Gemini client."""

import logging
import time
from collections.abc import Callable
from typing import Any, Literal, Protocol

from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field

from ledgerlens.cache import DiskCache
from ledgerlens.config import Settings
from ledgerlens.ratelimit import DailyQuotaExceeded, RateLimiter, pacific_today, with_retry

logger = logging.getLogger(__name__)

_CACHE_NAMESPACE = "llm_generate"
# As in `embed.py`: with backoff from 2s, six attempts wait 62s, past a per-minute window.
_ATTEMPTS = 6
_TEMPERATURE = 0


class ToolCall(BaseModel):
    id: str
    name: str
    args: dict[str, Any]


class ToolResult(BaseModel):
    call_id: str
    name: str
    content: dict[str, Any]


class Message(BaseModel):
    role: Literal["user", "model", "tool"]
    text: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_results: list[ToolResult] = Field(default_factory=list)
    # The model's own Content as JSON, sent back unchanged so its thought signatures survive.
    raw: dict[str, Any] | None = None


class ToolSpec(BaseModel):
    name: str
    description: str
    parameters: dict[str, Any]  # JSON schema


class LLMRequest(BaseModel):
    system: str
    messages: list[Message]
    tools: list[ToolSpec] = Field(default_factory=list)
    force_tool: str | None = None  # the model must call this function and no other


class LLMResponse(BaseModel):
    message: Message
    finish_reason: str
    input_tokens: int
    output_tokens: int
    cached: bool = False


class LLMError(RuntimeError):
    """The provider refused the request (an error other than a lasting 429).

    The message never holds the API key.
    """


class LLM(Protocol):
    model: str

    def generate(self, request: LLMRequest) -> LLMResponse: ...


class GeminiLLM:
    """Gemini chat with function calling, through the disk cache and the rate limiter."""

    def __init__(
        self,
        client: Any,
        model: str,
        cache: DiskCache,
        limiter: RateLimiter,
        *,
        max_output_tokens: int,
        api_key: str | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.client = client
        self.model = model
        self.cache = cache
        self.limiter = limiter
        self.max_output_tokens = max_output_tokens
        self._api_key = api_key  # only to keep it out of messages
        self._sleep = sleep

    @classmethod
    def from_settings(cls, s: Settings, cache: DiskCache) -> "GeminiLLM":
        if not s.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is not set")
        limiter = RateLimiter(
            s.agent_per_minute,
            60,
            daily_cap=s.agent_per_day,
            state_path=s.data_dir / "ratelimit.json",
            name=f"gemini_llm:{s.agent_model}",
            today=pacific_today,
        )
        return cls(
            genai.Client(api_key=s.gemini_api_key),
            s.agent_model,
            cache,
            limiter,
            max_output_tokens=s.agent_max_output_tokens,
            api_key=s.gemini_api_key,
        )

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Answer `request`, from the cache when the same request was answered before.

        Raises `DailyQuotaExceeded` when the quota is used up (the limiter's cap, or a 429
        that outlasts the retries), and `LLMError` when Gemini refuses the request.
        """
        key = {
            "model": self.model,
            "max_output_tokens": self.max_output_tokens,
            "temperature": _TEMPERATURE,
            "request": request.model_dump(mode="json"),
        }
        hit = self.cache.get(_CACHE_NAMESPACE, key)
        if hit is not None:
            return LLMResponse.model_validate(hit).model_copy(update={"cached": True})
        response = _from_gemini(self._request(request), message_index=len(request.messages))
        message = response.message
        # A reply with nothing to use (no candidates, a malformed call, a passing safety
        # stop) is not kept: the same request asked again gets a fresh try.
        if message.text or message.tool_calls:
            self.cache.set(_CACHE_NAMESPACE, key, response.model_dump(mode="json"))
        return response

    def _request(self, request: LLMRequest) -> types.GenerateContentResponse:
        contents = _merge_turns([_to_content(m) for m in request.messages])
        config = _config(request, self.max_output_tokens)

        def call() -> types.GenerateContentResponse:
            self.limiter.acquire()  # inside the retried call, so every attempt counts
            response: types.GenerateContentResponse = self.client.models.generate_content(
                model=self.model, contents=contents, config=config
            )
            return response

        try:
            return with_retry(
                call, attempts=_ATTEMPTS, is_retryable=_is_retryable, sleep=self._sleep
            )
        except errors.APIError as e:
            message = self._redact(str(e))
            if e.code == 429:
                # The message names the exhausted quota, which may not be a daily one.
                logger.warning("Gemini still answers 429 after %d attempts: %s", _ATTEMPTS, message)
                raise DailyQuotaExceeded(self.limiter.name) from None
            raise LLMError(f"Gemini refused the request: {message}") from None

    def _redact(self, message: str) -> str:
        return message.replace(self._api_key, "[redacted]") if self._api_key else message


def _config(request: LLMRequest, max_output_tokens: int) -> types.GenerateContentConfig:
    tools: list[types.ToolUnion] | None = None
    if request.tools:
        tools = [
            types.Tool(
                function_declarations=[
                    types.FunctionDeclaration(
                        name=t.name, description=t.description, parameters_json_schema=t.parameters
                    )
                    for t in request.tools
                ]
            )
        ]
    tool_config = None
    if request.force_tool is not None:
        tool_config = types.ToolConfig(
            function_calling_config=types.FunctionCallingConfig(
                mode=types.FunctionCallingConfigMode.ANY,
                allowed_function_names=[request.force_tool],
            )
        )
    return types.GenerateContentConfig(
        system_instruction=request.system,
        temperature=_TEMPERATURE,
        max_output_tokens=max_output_tokens,
        tools=tools,
        tool_config=tool_config,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )


def _merge_turns(contents: list[types.Content]) -> list[types.Content]:
    """Join neighbouring contents of the same role into one, parts in order.

    The loop can send two user turns in a row (tool results, then the final-call
    message; or the question, then a nudge). Gemini expects the roles to alternate.
    """
    merged: list[types.Content] = []
    for content in contents:
        if merged and merged[-1].role == content.role:
            last = merged[-1]
            parts = [*(last.parts or []), *(content.parts or [])]
            merged[-1] = types.Content(role=last.role, parts=parts)
        else:
            merged.append(content)
    return merged


def _to_content(message: Message) -> types.Content:
    if message.role == "tool":
        return types.Content(
            role="user",
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id=r.call_id, name=r.name, response=r.content
                    )
                )
                for r in message.tool_results
            ],
        )
    if message.raw is not None:
        return types.Content.model_validate(message.raw)
    parts = [types.Part(text=message.text)] if message.text else []
    parts += [
        types.Part(function_call=types.FunctionCall(id=c.id, name=c.name, args=c.args))
        for c in message.tool_calls
    ]
    return types.Content(role=message.role, parts=parts)


def _from_gemini(response: types.GenerateContentResponse, message_index: int) -> LLMResponse:
    """Convert Gemini's response to the message at `message_index` of the conversation.

    Calls without an id from Gemini get `call-<message_index>-<n>`, so that ids, and so
    the cache keys of the requests that follow, are the same on every run.
    """
    candidate = response.candidates[0] if response.candidates else None
    content = candidate.content if candidate is not None else None
    parts = (content.parts if content is not None else None) or []
    texts = [p.text for p in parts if p.text and not p.thought]
    function_calls = [p.function_call for p in parts if p.function_call is not None]
    calls = [
        ToolCall(id=f.id or f"call-{message_index}-{n}", name=f.name or "", args=dict(f.args or {}))
        for n, f in enumerate(function_calls)
    ]
    message = Message(
        role="model",
        text="".join(texts) or None,
        tool_calls=calls,
        raw=content.model_dump(mode="json", exclude_none=True) if content is not None else None,
    )
    usage = response.usage_metadata
    return LLMResponse(
        message=message,
        finish_reason=_finish_reason(response, candidate),
        input_tokens=(usage.prompt_token_count or 0) if usage else 0,
        # Thinking tokens are billed as output.
        output_tokens=((usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0))
        if usage
        else 0,
    )


def _finish_reason(
    response: types.GenerateContentResponse, candidate: types.Candidate | None
) -> str:
    if candidate is not None and candidate.finish_reason is not None:
        return str(candidate.finish_reason.value)
    feedback = response.prompt_feedback
    if feedback is not None and feedback.block_reason is not None:
        return f"BLOCKED_{feedback.block_reason.value}"
    return "UNKNOWN"


def _is_retryable(e: Exception) -> bool:
    return isinstance(e, errors.APIError) and (e.code == 429 or 500 <= e.code < 600)
