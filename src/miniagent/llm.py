from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Protocol

import httpx


class LLMError(Exception):
    pass


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict | None = None  # 非法 JSON 时为 None，由主循环回填错误
    raw_arguments: str = ""


@dataclass
class Message:
    role: str
    content: str
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[ToolCall] | None = None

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
    content: str | None = None
    reasoning: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)


class LLMClient(Protocol):
    def chat(self, messages: list[Message], tools_schema: list[dict]) -> LLMOutput:
        ...


def parse_chat_response(payload: dict) -> LLMOutput:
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


class OpenAICompatibleLLM:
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
                last_err = e
                if attempt == self.max_retries:
                    break
                time.sleep(self.retry_backoff * attempt)
                continue
            # 4xx（除 429）是请求问题，不重试
            if 400 <= resp.status_code < 500 and resp.status_code != 429:
                raise LLMError(f"LLM API {resp.status_code}: {resp.text[:200]}")
            # 5xx / 429 是瞬时问题，重试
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
