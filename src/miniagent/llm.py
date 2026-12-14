"""LLM 客户端与输出解析。

职责边界（刻意保持最小）：
1. ``LLMClient`` 协议 —— Agent 主循环只依赖这个接口，不依赖任何具体实现。
   因此测试里可以注入可编程的 Mock，真实运行注入 OpenAI 兼容客户端。
2. ``OpenAICompatibleLLM`` —— 用 httpx 直连 OpenAI 兼容协议（DeepSeek/vLLM/Ollama 等），
   不引入任何 agent 框架，也不依赖 openai SDK。
3. 响应解析 —— 把一次 chat 响应解析成三种东西之一或组合：
   思考过程（reasoning）、工具调用（tool_calls）、最终答案（content）。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Protocol

import httpx


class LLMError(Exception):
    """LLM 调用失败（网络/超时/服务端错误），区别于工具执行错误。"""


# ---------------------------------------------------------------------------
# 消息模型（统一内部表示，与具体协议解耦）
# ---------------------------------------------------------------------------

@dataclass
class ToolCall:
    """一次工具调用请求，来自 LLM 输出。"""

    id: str
    name: str
    #: arguments 解析成功时为 dict；JSON 非法时为 None，由主循环回填错误让模型自纠。
    arguments: dict | None = None
    #: 原始 JSON 字符串，错误回填时需要原文。
    raw_arguments: str = ""


@dataclass
class Message:
    """会话中的一条消息，角色对齐 OpenAI 协议（system/user/assistant/tool）。"""

    role: str
    content: str
    name: str | None = None                # tool 消息：工具名
    tool_call_id: str | None = None        # tool 消息：对应 assistant.tool_calls[i].id
    tool_calls: list[ToolCall] | None = None  # assistant 消息：本轮发起的工具调用

    def to_api_dict(self) -> dict:
        d: dict = {"role": self.role, "content": self.content}
        if self.name is not None:
            d["name"] = self.name
        if self.tool_call_id is not None:
            d["tool_call_id"] = self.tool_call_id
        if self.tool_calls is not None:
            d["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {
                        "name": c.name,
                        "arguments": c.raw_arguments or json.dumps(c.arguments or {}),
                    },
                }
                for c in self.tool_calls
            ]
        return d


@dataclass
class LLMOutput:
    """一次 LLM 调用的解析结果。"""

    content: str | None = None      # 最终答案（或带工具调用时的口播文本，可为空）
    reasoning: str | None = None    # 思考过程（DeepSeek 的 reasoning_content 等）
    tool_calls: list[ToolCall] = field(default_factory=list)


class LLMClient(Protocol):
    """Agent 依赖的最小 LLM 接口。"""

    def chat(self, messages: list[Message], tools_schema: list[dict]) -> LLMOutput:
        ...


# ---------------------------------------------------------------------------
# 响应解析（纯函数，可独立单测）
# ---------------------------------------------------------------------------

def parse_chat_response(payload: dict) -> LLMOutput:
    """把 OpenAI 兼容协议的 chat.completions 响应解析为 LLMOutput。

    - ``reasoning_content``：DeepSeek 等模型返回的思考过程
    - ``tool_calls``：function.arguments 是 JSON 字符串，解析失败不抛异常，
      而是把 arguments 置 None 并保留原文，让主循环有机会回填错误给模型自纠。
    - ``content``：最终答案文本
    """
    choice = payload["choices"][0]["message"]
    output = LLMOutput(
        content=choice.get("content") or None,
        reasoning=choice.get("reasoning_content") or None,
    )
    for tc in choice.get("tool_calls") or []:
        fn = tc.get("function", {})
        raw = fn.get("arguments") or "{}"
        try:
            args = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            args = None
        output.tool_calls.append(
            ToolCall(id=tc.get("id") or "", name=fn.get("name") or "", arguments=args, raw_arguments=raw)
        )
    return output


# ---------------------------------------------------------------------------
# OpenAI 兼容 HTTP 客户端
# ---------------------------------------------------------------------------

class OpenAICompatibleLLM:
    """直连 OpenAI 兼容协议的最小客户端。

    只处理：请求组装、网络重试（仅限可安全重试的错误）、响应解析。
    key 只从环境变量读取，绝不落盘到代码库。
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        *,
        timeout: float = 60.0,
        max_retries: int = 3,
        retry_backoff: float = 1.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff
        self._client = httpx.Client(
            timeout=httpx.Timeout(timeout, connect=10.0),
            headers={"Authorization": f"Bearer {api_key}"},
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "OpenAICompatibleLLM":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def chat(self, messages: list[Message], tools_schema: list[dict]) -> LLMOutput:
        body: dict = {
            "model": self.model,
            "messages": [m.to_api_dict() for m in messages],
        }
        if tools_schema:
            body["tools"] = tools_schema

        last_err: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self._client.post(f"{self.base_url}/chat/completions", json=body)
            except httpx.HTTPError as e:
                # 网络错误/超时：可安全重试
                last_err = e
                if attempt == self.max_retries:
                    break
                time.sleep(self.retry_backoff * attempt)  # 线性退避，够用即可
                continue
            # 4xx（除 429）是请求本身的问题，重试无意义，立即报错
            if 400 <= resp.status_code < 500 and resp.status_code != 429:
                raise LLMError(f"LLM API {resp.status_code}: {resp.text[:200]}")
            # 5xx / 429：服务端瞬时问题，值得重试
            if resp.status_code >= 400:
                last_err = httpx.HTTPStatusError(
                    f"status {resp.status_code}", request=resp.request, response=resp
                )
                if attempt == self.max_retries:
                    break
                time.sleep(self.retry_backoff * attempt)
                continue
            return parse_chat_response(resp.json())
        raise LLMError(f"LLM call failed after {self.max_retries} attempts: {last_err}")
