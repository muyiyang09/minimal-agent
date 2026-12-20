from __future__ import annotations

import pytest

from miniagent import (
    Agent, AgentConfig, LLMOutput, Message, SessionStore, ToolCall, default_registry,
)


class ScriptedLLM:
    def __init__(self, responses: list[LLMOutput]):
        self.responses = list(responses)
        self.calls: list[dict] = []

    def chat(self, messages: list[Message], tools_schema: list[dict]) -> LLMOutput:
        self.calls.append({"messages": list(messages), "tools_schema": tools_schema})
        if not self.responses:
            raise AssertionError("script exhausted: LLM was called more times than scripted")
        return self.responses.pop(0)


def tool_call(name: str, arguments: str, call_id: str = "call_1") -> ToolCall:
    import json

    return ToolCall(id=call_id, name=name, arguments=json.loads(arguments), raw_arguments=arguments)


@pytest.fixture
def make_agent():
    def _make(responses: list[LLMOutput], **config_overrides):
        llm = ScriptedLLM(responses)
        store = SessionStore()
        config = AgentConfig(**config_overrides)
        agent = Agent(llm=llm, registry=default_registry(), store=store, config=config)
        return agent, llm, store

    return _make
