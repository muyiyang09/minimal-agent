"""Session 管理。

笔试题要求：用户 A 开窗口 1（查天气记待办）、窗口 2（写周报记待办），
两个窗口是独立 session，可随时回来接着聊、互不影响。

这里用进程内的 dict 实现：session_id 是窗口的唯一标识，
messages 保存该窗口的完整对话历史，data 保存该窗口的工具状态（如 todo）。
"""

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
    #: session 级状态容器：todo 等有状态工具把数据放这里，随 session 天然隔离
    data: dict = field(default_factory=dict)

    def touch(self) -> None:
        self.last_active = time.time()


class SessionStore:
    """进程内 session 存储。

    锁只保护 dict 结构（增删改查），不保护单个 session 内的消息列表：
    单用户单窗口的读写在同一请求串行完成；若要多线程并发写同一 session，
    需要把锁粒度下放到 Session（README 中有说明）。
    """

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
