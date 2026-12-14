"""工具实现与注册机制测试。"""

import pytest

from miniagent import (
    Tool, ToolContext, ToolError, ToolRegistry,
    calculator_tool, search_tool, todo_tool, weather_tool,
)


def _ctx(session_data=None):
    return ToolContext(session_id="s1", session_data=session_data if session_data is not None else {})


# ---- calculator ----

@pytest.mark.parametrize("expr,expected", [
    ("1+2*3", "7"),
    ("(1+2)*3", "9"),
    ("2**10", "1024"),
    ("10//3", "3"),
    ("10%3", "1"),
    ("sqrt(16)+2", "6"),
    ("max(1,5,3)", "5"),
    ("abs(-5)", "5"),
    ("pi", "3.141592654"),
    ("2.5*2", "5"),
])
def test_calculator_valid(expr, expected):
    assert calculator_tool.func(_ctx(), expression=expr) == expected


@pytest.mark.parametrize("expr", [
    "__import__('os').system('dir')",
    "open('/etc/passwd').read()",
    "().__class__",
    "1;2",
    "x = 5",
    "lambda: 1",
    "[i for i in range(10)]",
])
def test_calculator_rejects_unsafe_input(expr):
    with pytest.raises(ToolError):
        calculator_tool.func(_ctx(), expression=expr)


def test_calculator_division_by_zero():
    with pytest.raises(ToolError):
        calculator_tool.func(_ctx(), expression="1/0")


# ---- search ----

def test_search_hit():
    out = search_tool.func(_ctx(), query="python")
    assert "Python" in out


def test_search_miss_lists_topics():
    out = search_tool.func(_ctx(), query="不存在的主题")
    assert "未找到" in out and "python" in out


# ---- todo（session 级隔离在这里验证） ----

def test_todo_add_list_done():
    data = {}
    ctx = _ctx(data)
    todo_tool.func(ctx, mode="add", text="买牛奶")
    todo_tool.func(ctx, mode="add", text="写周报")
    listed = todo_tool.func(ctx, mode="list")
    assert "买牛奶" in listed and "写周报" in listed
    done = todo_tool.func(ctx, mode="done", index=1)
    assert "已标记完成" in done
    listed = todo_tool.func(ctx, mode="list")
    assert "[x] 买牛奶" in listed and "[ ] 写周报" in listed


def test_todo_sessions_are_isolated():
    data_a, data_b = {}, {}
    todo_tool.func(_ctx(data_a), mode="add", text="A 的待办")
    assert "A 的待办" in todo_tool.func(_ctx(data_a), mode="list")
    assert "A 的待办" not in todo_tool.func(_ctx(data_b), mode="list")


def test_todo_errors():
    with pytest.raises(ToolError):
        todo_tool.func(_ctx(), mode="add", text="  ")
    with pytest.raises(ToolError):
        todo_tool.func(_ctx(), mode="done", index=99)
    with pytest.raises(ToolError):
        todo_tool.func(_ctx(), mode="unknown")


# ---- weather ----

def test_weather_known_city():
    assert "厦门" in weather_tool.func(_ctx(), city="厦门")


def test_weather_unknown_city():
    out = weather_tool.func(_ctx(), city="亚特兰蒂斯")
    assert "暂无" in out


# ---- 注册机制 ----

def test_registry_register_duplicate_rejected():
    registry = ToolRegistry()
    registry.register(calculator_tool)
    with pytest.raises(ValueError):
        registry.register(calculator_tool)


def test_registry_schema_export():
    registry = ToolRegistry()
    registry.register(calculator_tool)
    schema = registry.to_openai_schema()
    assert schema[0] == {
        "type": "function",
        "function": {"name": "calculator", "description": calculator_tool.description,
                     "parameters": calculator_tool.parameters},
    }


def test_registry_get_missing():
    assert ToolRegistry().get("nope") is None


def test_tool_validate_required_and_type():
    tool = Tool(name="t", description="d",
                parameters={"type": "object",
                            "properties": {"n": {"type": "integer"}},
                            "required": ["n"]},
                func=lambda ctx, **kw: "ok")
    tool.validate({"n": 3})  # 通过
    with pytest.raises(ToolError, match="missing required"):
        tool.validate({})
    with pytest.raises(ToolError, match="expected integer"):
        tool.validate({"n": "3"})


def test_tool_validate_tolerates_unknown_args():
    tool = Tool(name="t", description="d",
                parameters={"type": "object", "properties": {}}, func=lambda ctx, **kw: "ok")
    tool.validate({"extra": 1})  # 未知参数不报错，宽容处理
