from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

JSON_TYPE_MAP: dict[str, type] = {
    "string": str,
    "number": float,
    "integer": int,
    "boolean": bool,
    "array": list,
    "object": dict,
}


class ToolError(Exception):
    pass


@dataclass
class ToolContext:
    session_id: str
    session_data: dict


class ToolFunc(Protocol):
    def __call__(self, ctx: ToolContext, **kwargs: Any) -> str:
        ...


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    func: ToolFunc
    idempotent: bool = True

    def validate(self, args: dict) -> None:
        props = self.parameters.get("properties", {})
        for key in self.parameters.get("required", []):
            if key not in args:
                raise ToolError(f"missing required argument: {key}")
        for key, value in args.items():
            prop = props.get(key)
            if prop is None:
                continue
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
