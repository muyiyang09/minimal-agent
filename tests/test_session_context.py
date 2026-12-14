"""Session 隔离与 context 组装/压缩测试。"""

from miniagent import Message
from miniagent.context import build_messages

SYSTEM = "sys"
MAX_TOOL = 200


# ---- session 隔离（Agent 层） ----

def test_two_windows_are_independent(make_agent):
    """用户 A：窗口 1 查天气记待办；窗口 2 写周报记待办。两者互不影响。"""
    from miniagent import LLMOutput
    from tests.conftest import tool_call

    def final(text):
        return LLMOutput(content=text)

    agent, llm, store = make_agent([
        LLMOutput(content=None, tool_calls=[tool_call("weather", '{"city": "北京"}', "c1")]),
        LLMOutput(content=None, tool_calls=[tool_call("todo", '{"mode": "add", "text": "查天气的待办"}', "c2")]),
        final("窗口1完成"),
        LLMOutput(content=None, tool_calls=[tool_call("todo", '{"mode": "add", "text": "写周报"}', "c3")]),
        final("窗口2完成"),
        # 回到窗口 1 追问：能读到窗口 1 自己的历史
        LLMOutput(content=None, tool_calls=[tool_call("todo", '{"mode": "list"}', "c4")]),
        final("窗口1有1条待办"),
    ])

    assert agent.run("window_1", "查一下北京天气，再记个待办").answer == "窗口1完成"
    assert agent.run("window_2", "帮我写周报，先记个待办").answer == "窗口2完成"

    # 窗口 1 的 session 数据只含自己的 todo
    s1 = store.get("window_1")
    assert any("查天气的待办" in t["text"] for t in s1.data["todos"])
    assert all("写周报" not in t["text"] for t in s1.data["todos"])

    # 回到窗口 1 继续聊，收到的历史里不应包含窗口 2 的输入
    result = agent.run("window_1", "我的待办有哪些？")
    assert result.answer == "窗口1有1条待办"
    last_call = llm.calls[-1]["messages"]
    assert not any("写周报" in m.content for m in last_call)
    assert any("查天气的待办" in m.content for m in last_call)


def test_same_session_keeps_history(make_agent):
    """纯对话追问：同一 session 的后续调用能看到之前的用户输入与助手回复。"""
    from miniagent import LLMOutput

    agent, llm, _ = make_agent([LLMOutput(content="我是小助手"), LLMOutput(content="刚才你问了「你好」")])
    assert agent.run("s1", "你好").answer == "我是小助手"
    agent.run("s1", "我刚才说了什么？")
    second_call = llm.calls[1]["messages"]
    assert any("你好" in m.content and m.role == "user" for m in second_call)
    assert any("我是小助手" in m.content for m in second_call)


# ---- context 压缩（纯函数） ----

def _history() -> list[Message]:
    return [
        Message(role="user", content="第一问"),
        Message(role="assistant", content="第一答"),
        Message(role="user", content="第二问"),
        Message(role="assistant", content="第二答"),
    ]


def test_build_messages_basic():
    msgs = build_messages(SYSTEM, _history(), max_context_chars=10000, max_tool_result_chars=MAX_TOOL)
    assert msgs[0].role == "system" and msgs[0].content == "sys"
    assert [m.content for m in msgs[1:]] == ["第一问", "第一答", "第二问", "第二答"]


def test_truncate_long_tool_result():
    long_result = "x" * 500
    history = [
        Message(role="user", content="问"),
        Message(role="assistant", content="", tool_calls=[]),
        Message(role="tool", name="search", tool_call_id="c1", content=long_result),
    ]
    msgs = build_messages(SYSTEM, history, max_context_chars=10000, max_tool_result_chars=200)
    tool_msg = [m for m in msgs if m.role == "tool"][0]
    assert len(tool_msg.content) < 500
    assert "中间省略" in tool_msg.content
    # 原始历史未被污染
    assert len(history[2].content) == 500


def test_budget_drops_oldest_rounds():
    # 三轮各 200 字符；预算 500：system(3) + 省略提示后只够放最近两轮
    history = [
        Message(role="user", content="x" * 100),
        Message(role="assistant", content="x" * 100),
        Message(role="user", content="y" * 100),
        Message(role="assistant", content="y" * 100),
        Message(role="user", content="z" * 100),
        Message(role="assistant", content="z" * 100),
    ]
    msgs = build_messages(SYSTEM, history, max_context_chars=500, max_tool_result_chars=MAX_TOOL)
    contents = [m.content for m in msgs]
    assert "x" * 100 not in contents                    # 最旧一轮被丢弃
    assert "y" * 100 in contents and "z" * 100 in contents  # 最近两轮保留
    assert any("省略" in c for c in contents)            # 有省略提示


def test_budget_keeps_orphan_free_rounds():
    """tool_calls 与其 tool 结果同轮，整轮保留/丢弃，绝不出现孤儿消息。"""
    history = [
        Message(role="user", content="x" * 100),
        Message(role="assistant", content="", tool_calls=[__import__("miniagent").ToolCall(
            id="c1", name="calculator", arguments={"expression": "1"}, raw_arguments="{}")]),
        Message(role="tool", name="calculator", tool_call_id="c1", content="t" * 100),
        Message(role="user", content="y" * 100),
        Message(role="assistant", content="a2" * 100),
    ]
    msgs = build_messages(SYSTEM, history, max_context_chars=400, max_tool_result_chars=MAX_TOOL)
    call_ids = {c.id for m in msgs if m.tool_calls for c in m.tool_calls}
    tool_ids = {m.tool_call_id for m in msgs if m.role == "tool"}
    # 无论轮 1 被保留还是丢弃，保留的 assistant.tool_calls 与 tool 结果必须一一对应
    assert tool_ids == call_ids


def test_single_round_over_budget_still_kept():
    """单轮超预算：至少保住最近一轮，保证 LLM 至少能回答。"""
    history = [Message(role="user", content="u" * 1000), Message(role="assistant", content="a" * 1000)]
    msgs = build_messages(SYSTEM, history, max_context_chars=100, max_tool_result_chars=MAX_TOOL)
    assert len([m for m in msgs if m.role == "user"]) == 1


def test_empty_history():
    msgs = build_messages(SYSTEM, [], max_context_chars=100, max_tool_result_chars=MAX_TOOL)
    assert len(msgs) == 1 and msgs[0].role == "system"
