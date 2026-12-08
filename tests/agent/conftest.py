"""A scripted language model, so agent tests make no network calls."""

from collections.abc import Callable

import pytest

from ledgerlens.agent.llm import LLMRequest, LLMResponse, Message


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
