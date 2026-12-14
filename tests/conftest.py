"""测试共享 fixture：可编程 Mock LLM 与 Agent 工厂。

Mock 的价值：LLMClient 是协议而不是具体类，Agent 只依赖协议，
所以测试不需要真实 API、不需要 key、结果完全确定。
"""

from __future__ import annotations

import pytest

from miniagent import (
    Agent, AgentConfig, LLMOutput, Message, SessionStore, ToolCall, default_registry,
)


class ScriptedLLM:
    """按脚本依次返回预设 LLMOutput，并记录每次收到的 messages/tools_schema。"""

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
    """返回 (agent, llm, store) 三元组工厂，可自定义脚本响应与配置。"""

    def _make(responses: list[LLMOutput], **config_overrides):
        llm = ScriptedLLM(responses)
        store = SessionStore()
        config = AgentConfig(**config_overrides)
        agent = Agent(llm=llm, registry=default_registry(), store=store, config=config)
        return agent, llm, store

    return _make
