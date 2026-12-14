"""Agent 主循环行为测试：工具调用链、自纠错、异常处理、max_turns。"""

from miniagent import LLMError, LLMOutput, ToolCall
from tests.conftest import tool_call


def _final(text: str) -> LLMOutput:
    return LLMOutput(content=text)


def test_simple_direct_reply_no_tool(make_agent):
    agent, llm, _ = make_agent([_final("你好，有什么可以帮你？")])
    result = agent.run(session_id=None, user_input="你好")
    assert result.answer == "你好，有什么可以帮你？"
    assert result.turns == 1


def test_tool_call_then_final_answer(make_agent):
    """Step two 决策调工具 → Step three 执行 → Step four 回到 loop → 最终答案。"""
    agent, llm, _ = make_agent([
        LLMOutput(content=None, tool_calls=[tool_call("calculator", '{"expression": "1+2*3"}')]),
        _final("结果是 7"),
    ])
    result = agent.run("s1", "帮我算 1+2*3")
    assert result.answer == "结果是 7"
    assert result.turns == 2
    # 第二轮 LLM 收到的 messages 里应包含工具结果（回填生效）
    second_call_messages = llm.calls[1]["messages"]
    tool_msgs = [m for m in second_call_messages if m.role == "tool"]
    assert len(tool_msgs) == 1
    assert tool_msgs[0].name == "calculator"
    assert tool_msgs[0].content == "7"
    assert tool_msgs[0].tool_call_id == "call_1"


def test_multi_step_tool_chain(make_agent):
    """一轮里模型可以连续调用多个工具，或多轮工具链。"""
    agent, llm, _ = make_agent([
        LLMOutput(content=None, tool_calls=[tool_call("search", '{"query": "python"}', "c1")]),
        LLMOutput(content=None, tool_calls=[tool_call("weather", '{"city": "北京"}', "c2")]),
        _final("都查好了"),
    ])
    result = agent.run("s1", "查一下 python 和北京天气")
    assert result.answer == "都查好了"
    assert result.turns == 3


def test_unknown_tool_feedback_then_recover(make_agent):
    """未知工具 → 错误回填 → 模型自纠为合法工具 → 正常完成。"""
    agent, llm, _ = make_agent([
        LLMOutput(content=None, tool_calls=[tool_call("no_such_tool", '{}', "c1")]),
        LLMOutput(content=None, tool_calls=[tool_call("calculator", '{"expression": "2+2"}', "c2")]),
        _final("答案是 4"),
    ])
    result = agent.run("s1", "算一下")
    assert result.answer == "答案是 4"
    # 回填的错误消息包含可用工具列表
    feedback = [m.content for m in llm.calls[1]["messages"] if m.role == "tool"][0]
    assert "未知工具" in feedback and "calculator" in feedback


def test_broken_arguments_json_feedback_then_recover(make_agent):
    """arguments 非法 JSON → 回填错误 → 模型重新生成合法调用。"""
    broken = ToolCall(id="c1", name="calculator", arguments=None, raw_arguments='{"expression": 1+')
    agent, llm, _ = make_agent([
        LLMOutput(content=None, tool_calls=[broken]),
        LLMOutput(content=None, tool_calls=[tool_call("calculator", '{"expression": "1+1"}', "c2")]),
        _final("结果是 2"),
    ])
    result = agent.run("s1", "算一下")
    assert result.answer == "结果是 2"
    feedback = [m.content for m in llm.calls[1]["messages"] if m.role == "tool"][0]
    assert "不是合法 JSON" in feedback


def test_tool_execution_error_feedback(make_agent):
    """工具抛业务错误（如除零）→ 错误回填，模型给出解释而非崩溃。"""
    agent, llm, _ = make_agent([
        LLMOutput(content=None, tool_calls=[tool_call("calculator", '{"expression": "1/0"}')]),
        _final("抱歉，除数不能为 0"),
    ])
    result = agent.run("s1", "算 1/0")
    assert result.answer == "抱歉，除数不能为 0"
    feedback = [m.content for m in llm.calls[1]["messages"] if m.role == "tool"][0]
    assert feedback.startswith("error:")


def test_max_turns_graceful_stop(make_agent):
    """模型死循环调工具时，max_turns 触发优雅终止。"""
    agent, llm, _ = make_agent(
        [LLMOutput(content=None, tool_calls=[tool_call("search", '{"query": "python"}', f"c{i}")])
         for i in range(5)],
        max_turns=3,
    )
    result = agent.run("s1", "开始")
    assert "最大轮次" in result.answer
    assert result.turns == 3
    # 只调用了 max_turns 次 LLM
    assert len(llm.calls) == 3


def test_llm_failure_returns_error_answer(make_agent):
    class BrokenLLM:
        def chat(self, messages, tools_schema):
            raise LLMError("LLM call failed after 3 attempts: timeout")

    from miniagent import Agent, default_registry
    from miniagent.session import SessionStore

    agent = Agent(llm=BrokenLLM(), registry=default_registry(), store=SessionStore())
    result = agent.run("s1", "你好")
    assert result.answer.startswith("[错误]")
    assert any(e.type == "error" for e in result.trace)


def test_empty_content_fallback(make_agent):
    agent, llm, _ = make_agent([LLMOutput(content=None, tool_calls=[])])
    result = agent.run("s1", "hi")
    assert result.answer == "（模型未返回文本内容）"


def test_followup_with_tool_sees_history(make_agent):
    """带工具的追问：第二轮 LLM 调用能拿到第一轮的完整历史。"""
    agent, llm, _ = make_agent([
        LLMOutput(content=None, tool_calls=[tool_call("todo", '{"mode": "add", "text": "买牛奶"}', "c1")]),
        _final("已记录待办"),
        LLMOutput(content=None, tool_calls=[tool_call("todo", '{"mode": "list"}', "c2")]),
        _final("当前有 1 条待办：买牛奶"),
    ])
    assert agent.run("s1", "记一下买牛奶").answer == "已记录待办"
    result = agent.run("s1", "我刚才记了什么？")
    assert result.answer == "当前有 1 条待办：买牛奶"
    # 第三轮收到的 messages 里应包含第一轮的用户输入与工具结果
    third_call = llm.calls[2]["messages"]
    contents = [m.content for m in third_call]
    assert any("记一下买牛奶" in c for c in contents)
    assert any("已记录待办" in c for c in contents)
