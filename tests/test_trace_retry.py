"""trace 日志与幂等重试测试。"""

from miniagent import LLMOutput, Tool, ToolContext, ToolError, ToolRegistry
from tests.conftest import tool_call


def test_trace_event_sequence(make_agent):
    agent, _, _ = make_agent([
        LLMOutput(content=None, reasoning="先算一下",
                  tool_calls=[tool_call("calculator", '{"expression": "2+2"}')]),
        LLMOutput(content="答案是 4"),
    ])
    result = agent.run("s1", "2+2 等于几")
    types = [e.type for e in result.trace]
    assert types == ["llm_call", "tool_call", "tool_result", "llm_call", "final"]
    # 思考过程被记录
    assert result.trace[0].detail["reasoning"] == "先算一下"
    # 工具事件带 call_id，可与 LLM 决策一一对应
    tool_events = [e for e in result.trace if e.type in ("tool_call", "tool_result")]
    assert all(e.detail["call_id"] == "call_1" for e in tool_events)
    # 耗时记录在 tool_result 事件上（tool_call 是开始事件）
    assert result.trace[2].duration_ms is not None
    # 第二轮 llm_call 记录了 context 规模
    assert result.trace[3].detail["context_messages"] > 3


def test_idempotent_tool_retries_on_internal_error(make_agent):
    """幂等工具内部异常 → 自动重试一次成功（架构题第 4 题的落地）。"""

    calls = {"n": 0}

    def flaky(ctx, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("transient db error")
        return "第二次成功"

    registry = ToolRegistry()
    registry.register(Tool(name="flaky", description="d",
                           parameters={"type": "object", "properties": {}},
                           func=flaky, idempotent=True))

    agent, _, _ = make_agent([
        LLMOutput(content=None, tool_calls=[tool_call("flaky", "{}")]),
        LLMOutput(content="完成"),
    ])
    agent.registry = registry
    result = agent.run("s1", "跑一下")
    assert result.answer == "完成"
    assert calls["n"] == 2
    types = [e.type for e in result.trace]
    assert types.count("tool_retry") == 1
    assert "transient" in result.trace[[t.type for t in result.trace].index("tool_retry")].detail["reason"]


def test_non_idempotent_tool_does_not_retry(make_agent):
    """非幂等工具（如 todo 写操作）内部异常不自动重试，错误回填给模型。"""

    def boom(ctx, **kwargs):
        raise RuntimeError("boom")

    registry = ToolRegistry()
    registry.register(Tool(name="boom", description="d",
                           parameters={"type": "object", "properties": {}},
                           func=boom, idempotent=False))

    agent, _, _ = make_agent([
        LLMOutput(content=None, tool_calls=[tool_call("boom", "{}")]),
        LLMOutput(content="工具失败了，抱歉"),
    ])
    agent.registry = registry
    result = agent.run("s1", "跑一下")
    assert result.answer == "工具失败了，抱歉"
    assert not any(e.type == "tool_retry" for e in result.trace)
    # 异常已回填给模型
    feedback = result.trace[2].detail["result"]
    assert "boom" in feedback


def test_tool_error_not_retried(make_agent):
    """参数类业务错误（ToolError）重试无意义，直接回填。"""
    registry = ToolRegistry()
    registry.register(Tool(name="strict", description="d",
                           parameters={"type": "object",
                                       "properties": {"x": {"type": "integer"}},
                                       "required": ["x"]},
                           func=lambda ctx, **kw: "ok", idempotent=True))
    agent, _, _ = make_agent([
        LLMOutput(content=None, tool_calls=[tool_call("strict", '{"wrong": 1}')]),
        LLMOutput(content="参数错了"),
    ])
    agent.registry = registry
    result = agent.run("s1", "跑")
    assert result.answer == "参数错了"
    assert not any(e.type == "tool_retry" for e in result.trace)
