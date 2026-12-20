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
    msgs = [
        replace(m, content=_truncate(m.content, max_tool_result_chars))
        if m.role == "tool" and len(m.content) > max_tool_result_chars
        else m
        for m in history
    ]

    # 按轮分块，整轮保留/丢弃，避免出现 orphan 消息
    rounds: list[list[Message]] = []
    current: list[Message] = []
    for m in msgs:
        if m.role == "user" and current:
            rounds.append(current)
            current = []
        current.append(m)
    if current:
        rounds.append(current)

    budget = max_context_chars - len(system_prompt)
    kept: list[list[Message]] = []
    used = 0
    omitted = False
    for rnd in reversed(rounds):
        rnd_size = sum(_message_size(m) for m in rnd)
        if used + rnd_size > budget:
            if not kept:
                kept.append(rnd)  # 单轮超预算至少保住最近一轮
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
