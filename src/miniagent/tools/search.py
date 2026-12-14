"""search 工具：当前为 mock 实现（内置小知识库做关键词匹配）。

替换真实搜索引擎时只需改 _search 内部实现，
保持函数签名（ctx, query -> str）与 Schema 不变，Agent 主流程零改动。
"""

from __future__ import annotations

from .base import Tool, ToolContext

_KNOWLEDGE_BASE: dict[str, str] = {
    "python": "Python 是一种解释型、动态类型的高级编程语言，广泛用于 Web 后端、数据科学和 AI 开发。",
    "agent": "智能体（Agent）通常由 LLM、工具调用、记忆（session/context）和循环（loop）四部分组成。",
    "redis": "Redis 是内存键值数据库，支持字符串/哈希/列表/集合等结构，常用作缓存、限流与幂等键存储。",
    "幂等": "幂等指同一操作执行一次与执行多次的结果一致；写操作常通过幂等键（idempotency key）实现。",
    "限流": "限流用于保护系统过载，常见算法有固定窗口、滑动窗口、令牌桶与漏桶。",
    "飞书": "飞书是字节跳动推出的企业协作平台，提供文档、表格、多维表格与开放 API。",
}


def _search(ctx: ToolContext, query: str) -> str:
    hits = [
        f"- {topic}: {text}"
        for topic, text in _KNOWLEDGE_BASE.items()
        if topic in query or query in topic
    ]
    if not hits:
        return f"（mock 搜索）未找到与 {query!r} 相关的内容。内置知识库主题：{', '.join(_KNOWLEDGE_BASE)}"
    return "（mock 搜索）找到以下内容：\n" + "\n".join(hits)


search_tool = Tool(
    name="search",
    description="搜索内置知识库获取信息（当前为 mock 实现）。当用户询问事实性知识、概念解释时使用。",
    parameters={
        "type": "object",
        "properties": {"query": {"type": "string", "description": "搜索关键词"}},
        "required": ["query"],
    },
    func=_search,
    idempotent=True,
)
