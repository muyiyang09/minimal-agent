"""工具抽象与注册机制。

一个工具 = 名称 + 描述 + 参数 JSON Schema + 执行函数（+ 幂等标注）。
注册表负责：登记工具、按名称查找、导出 OpenAI 兼容的 tools 列表供 LLM 决策。

幂等标注（idempotent）的动机见 ARCHITECTURE_Q4.md 第 4 题：
运行时据此决定重试策略 —— 幂等工具失败后可安全自动重试，
非幂等工具（下单/扣款/发送）必须配合幂等键才能重试。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Protocol

JSON_TYPE_MAP: dict[str, type] = {
    "string": str,
    "number": float,
    "integer": int,
    "boolean": bool,
    "array": list,
    "object": dict,
}


class ToolError(Exception):
    """工具执行失败。运行时捕获后会把错误文本回填给 LLM，让模型自行修正。"""


@dataclass
class ToolContext:
    """工具执行时可见的上下文。

    session_data 是 session 级别的状态容器：todo 这类需要"记住"的工具
    把数据写在这里，天然随 session 隔离 —— 用户 A 的窗口 1 和窗口 2 互不影响。
    """

    session_id: str
    session_data: dict


class ToolFunc(Protocol):
    def __call__(self, ctx: ToolContext, **kwargs: Any) -> str:
        ...


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict  # JSON Schema（object 类型，描述参数约束）
    func: ToolFunc
    idempotent: bool = True  # 无副作用的读类工具默认幂等

    def validate(self, args: dict) -> None:
        """最小参数校验：required 必填 + 基础类型匹配。

        校验失败抛 ToolError，错误文本会被回填给 LLM 触发自纠，
        而不是让整个会话崩溃。
        """
        props = self.parameters.get("properties", {})
        for key in self.parameters.get("required", []):
            if key not in args:
                raise ToolError(f"missing required argument: {key}")
        for key, value in args.items():
            prop = props.get(key)
            if prop is None:
                continue  # 未知参数宽容处理，避免过度约束模型
            expected = JSON_TYPE_MAP.get(prop.get("type", ""))
            if expected is not None and value is not None and not isinstance(value, expected):
                raise ToolError(f"argument {key!r}: expected {prop.get('type')}, got {type(value).__name__}")


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> Tool:
        if tool.name in self._tools:
            raise ValueError(f"tool already registered: {tool.name}")
        self._tools[tool.name] = tool
        return tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools)

    def to_openai_schema(self) -> list[dict]:
        """导出 OpenAI 兼容的工具描述，LLM 基于它自主决策调用哪个工具。"""
        return [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            }
            for t in self._tools.values()
        ]
