"""Context 组装与基础压缩。

memory 的召回时机：每次调用 LLM 之前，由 Agent 主循环调用 build_messages()，
从 session.messages 全量召回并组装成当次请求的 messages 序列。
memory 的放置方式：用户输入、助手回复、工具调用与工具结果全部按时间顺序
append 进 session.messages，即"对话历史即记忆"。

基础压缩只做两件事（复杂压缩如摘要/向量召回不在本题范围）：
1. 单条工具结果超长 → 截断（保留头尾）
2. 总长度超预算 → 按"轮"从旧到新丢弃，并在最前面插入省略提示

"轮"的定义：从一个 user 消息开始，连同其后的 assistant/tool 消息，
直到下一个 user 消息之前。按轮整体丢弃能保证消息序列始终合法 ——
不会出现 assistant.tool_calls 被删掉、而对应的 tool 结果还在的孤儿消息。
"""

from __future__ import annotations

from dataclasses import replace

from .llm import Message

_OMIT_NOTE = Message(role="system", content="[较早的对话因长度限制被省略]")


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = limit // 2
    return text[:head] + f"\n...[中间省略 {len(text) - limit} 字符]...\n" + text[-(limit - head):]


def _message_size(m: Message) -> int:
    size = len(m.content)
    for c in m.tool_calls or []:
        size += len(c.raw_arguments)
    return size


def build_messages(
    system_prompt: str,
    history: list[Message],
    *,
    max_context_chars: int,
    max_tool_result_chars: int,
) -> list[Message]:
    """组装发给 LLM 的 messages。

    纯函数：不改动 history 中的原始消息，截断只作用于副本。
    """
    # 1. 工具结果超长截断（只作用于副本，不污染 session 原始历史）
    msgs = [
        replace(m, content=_truncate(m.content, max_tool_result_chars))
        if m.role == "tool" and len(m.content) > max_tool_result_chars
        else m
        for m in history
    ]

    # 2. 按轮分块
    rounds: list[list[Message]] = []
    current: list[Message] = []
    for m in msgs:
        if m.role == "user" and current:
            rounds.append(current)
            current = []
        current.append(m)
    if current:
        rounds.append(current)

    # 3. 预算控制：从最新一轮往前保留，直到放不下
    budget = max_context_chars - len(system_prompt)
    kept: list[list[Message]] = []
    used = 0
    omitted = False
    for rnd in reversed(rounds):
        rnd_size = sum(_message_size(m) for m in rnd)
        if used + rnd_size > budget:
            if not kept:
                kept.append(rnd)  # 单轮就超预算：至少保住最近一轮
            omitted = True
            break
        kept.append(rnd)
        used += rnd_size

    result = [Message(role="system", content=system_prompt)]
    if omitted:
        result.append(_OMIT_NOTE)
    for rnd in reversed(kept):
        result.extend(rnd)
    return result
