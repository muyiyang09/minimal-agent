from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field

from .llm import Message


@dataclass
class Session:
    id: str
    created_at: float = field(default_factory=time.time)
    last_active: float = field(default_factory=time.time)
    messages: list[Message] = field(default_factory=list)
    data: dict = field(default_factory=dict)

    def touch(self) -> None:
        self.last_active = time.time()


class SessionStore:
    def __init__(self) -> None:
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    def get_or_create(self, session_id: str | None = None) -> Session:
        if session_id is None:
            session_id = uuid.uuid4().hex
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                session = Session(id=session_id)
                self._sessions[session_id] = session
            session.touch()
            return session

    def get(self, session_id: str) -> Session | None:
        with self._lock:
            return self._sessions.get(session_id)

    def delete(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)
