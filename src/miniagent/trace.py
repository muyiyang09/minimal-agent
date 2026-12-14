"""工具调用 trace / 执行日志。

每次 Agent.run 产生一组 TraceEvent，按时间顺序记录：
llm_call（模型输入决策）、tool_call / tool_result（工具执行与耗时）、
tool_retry（幂等工具自动重试）、final / error（结束方式）。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class TraceEvent:
    turn: int                      # 处于主循环的第几轮
    type: str                      # llm_call | tool_call | tool_result | tool_retry | final | error
    detail: dict[str, Any]
    ts: float = field(default_factory=time.time)
    duration_ms: float | None = None

    def to_dict(self) -> dict:
        return {"turn": self.turn, "type": self.type, "detail": self.detail,
                "ts": self.ts, "duration_ms": self.duration_ms}


class Tracer:
    def __init__(self) -> None:
        self.events: list[TraceEvent] = []

    def add(self, turn: int, type_: str, detail: dict, duration_ms: float | None = None) -> None:
        self.events.append(TraceEvent(turn=turn, type=type_, detail=detail, duration_ms=duration_ms))

    def to_dicts(self) -> list[dict]:
        return [e.to_dict() for e in self.events]
