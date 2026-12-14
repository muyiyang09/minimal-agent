"""todo 工具：session 级待办管理。

数据放在 ctx.session_data["todos"] —— 即当前 session 的状态容器里，
所以用户 A 的窗口 1 与窗口 2 的待办天然隔离、互不影响（笔试题 session 管理要求）。

模式：
- add:    记一条待办
- list:   列出全部待办（含完成状态）
- done:   按序号标记完成（序号从 1 开始）
"""

from __future__ import annotations

from .base import Tool, ToolContext, ToolError

_KEY = "todos"


def _todo(ctx: ToolContext, mode: str, text: str = "", index: int = 0) -> str:
    todos: list[dict] = ctx.session_data.setdefault(_KEY, [])
    if mode == "add":
        if not text.strip():
            raise ToolError("mode=add 需要非空的 text")
        todos.append({"text": text.strip(), "done": False})
        return f"已记录待办（共 {len(todos)} 条）：{todos[-1]['text']}"
    if mode == "list":
        if not todos:
            return "当前没有待办。"
        lines = [f"{i + 1}. [{'x' if t['done'] else ' '}] {t['text']}" for i, t in enumerate(todos)]
        return "当前待办：\n" + "\n".join(lines)
    if mode == "done":
        if index < 1 or index > len(todos):
            raise ToolError(f"index 超出范围，当前共 {len(todos)} 条待办")
        todos[index - 1]["done"] = True
        return f"第 {index} 条已标记完成：{todos[index - 1]['text']}"
    raise ToolError(f"未知 mode: {mode}（可选 add/list/done）")


todo_tool = Tool(
    name="todo",
    description="管理当前会话的待办事项：add 新增、list 列出、done 按序号标记完成。",
    parameters={
        "type": "object",
        "properties": {
            "mode": {"type": "string", "enum": ["add", "list", "done"], "description": "操作类型"},
            "text": {"type": "string", "description": "add 时的待办内容"},
            "index": {"type": "integer", "description": "done 时的待办序号（从 1 开始）"},
        },
        "required": ["mode"],
    },
    func=_todo,
    idempotent=False,  # 写操作，重试需谨慎（见 ARCHITECTURE_Q4.md）
)
