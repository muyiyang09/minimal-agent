"""calculator 工具：AST 白名单的安全表达式求值。

为什么不用 eval()：eval 会执行任意 Python 代码（__import__('os').system(...)），
工具参数来自 LLM 输出，属于不可信输入。这里用 ast 遍历表达式树，
只放行算术运算符、字面量常量和白名单函数，其余节点一律拒绝。
"""

from __future__ import annotations

import ast
import math
import operator
from typing import Any

from .base import Tool, ToolContext, ToolError

_BIN_OPS: dict[type, Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type, Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_FUNCTIONS: dict[str, Any] = {
    "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "log": math.log, "log2": math.log2, "log10": math.log10,
    "abs": abs, "round": round, "pow": pow, "min": min, "max": max,
    "floor": math.floor, "ceil": math.ceil,
    "pi": math.pi, "e": math.e,
}


def _eval_node(node: ast.AST) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        return _BIN_OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCTIONS:
        args = [_eval_node(a) for a in node.args]
        return _FUNCTIONS[node.func.id](*args)
    # 常量名（pi/e）：只放行数值，函数对象一律拒绝
    if isinstance(node, ast.Name) and isinstance(_FUNCTIONS.get(node.id), (int, float)):
        return _FUNCTIONS[node.id]
    raise ToolError(f"unsupported expression element: {type(node).__name__}")


def _calculate(ctx: ToolContext, expression: str) -> str:
    try:
        tree = ast.parse(expression, mode="eval")
        result = _eval_node(tree)
    except ToolError as e:
        raise e
    except (SyntaxError, ZeroDivisionError, OverflowError, ValueError, TypeError) as e:
        raise ToolError(f"calculation failed: {e}")
    if isinstance(result, float):
        return f"{result:.10g}"
    return str(result)


calculator_tool = Tool(
    name="calculator",
    description="安全计算数学表达式，支持 + - * / // % ** 括号，以及 sqrt/sin/cos/tan/log/abs/round/pow/min/max/floor/ceil/pi/e。",
    parameters={
        "type": "object",
        "properties": {"expression": {"type": "string", "description": "数学表达式，如 '(1+2)*3' 或 'sqrt(16)+2**3'"}},
        "required": ["expression"],
    },
    func=_calculate,
    idempotent=True,
)
