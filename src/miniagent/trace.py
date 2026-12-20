from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class TraceEvent:
    turn: int
    type: str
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
