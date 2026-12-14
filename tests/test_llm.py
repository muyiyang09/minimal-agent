"""LLM 响应解析与客户端协议的单元测试。"""

import json

import pytest

from miniagent.llm import LLMError, Message, OpenAICompatibleLLM, parse_chat_response


def _payload(message: dict) -> dict:
    return {"choices": [{"message": message}]}


def test_parse_plain_answer():
    out = parse_chat_response(_payload({"content": "你好！"}))
    assert out.content == "你好！"
    assert out.reasoning is None
    assert out.tool_calls == []


def test_parse_reasoning_content():
    out = parse_chat_response(_payload({"content": "结果是 3", "reasoning_content": "先算 1+2"}))
    assert out.reasoning == "先算 1+2"
    assert out.content == "结果是 3"


def test_parse_tool_calls():
    out = parse_chat_response(_payload({
        "content": None,
        "tool_calls": [{
            "id": "call_9",
            "type": "function",
            "function": {"name": "calculator", "arguments": '{"expression": "1+2"}'},
        }],
    }))
    assert len(out.tool_calls) == 1
    call = out.tool_calls[0]
    assert call.id == "call_9"
    assert call.name == "calculator"
    assert call.arguments == {"expression": "1+2"}
    assert call.raw_arguments == '{"expression": "1+2"}'


def test_parse_broken_arguments_json():
    """arguments 非法 JSON 时不抛异常，arguments 置 None 并保留原文，供主循环回填错误。"""
    out = parse_chat_response(_payload({
        "tool_calls": [{
            "id": "call_1",
            "function": {"name": "calculator", "arguments": '{"expression": 1+2'},
        }],
    }))
    assert out.tool_calls[0].arguments is None
    assert out.tool_calls[0].raw_arguments == '{"expression": 1+2'


def test_parse_no_tool_calls_field():
    out = parse_chat_response(_payload({"content": "ok"}))
    assert out.tool_calls == []


def test_message_to_api_dict_roundtrip():
    call = parse_chat_response(_payload({
        "tool_calls": [{"id": "c1", "function": {"name": "todo", "arguments": '{"mode": "add"}'}}],
    })).tool_calls[0]
    msg = Message(role="assistant", content="", tool_calls=[call])
    api = msg.to_api_dict()
    assert api["tool_calls"][0]["function"]["arguments"] == '{"mode": "add"}'
    tool_msg = Message(role="tool", content="ok", name="todo", tool_call_id="c1")
    assert tool_msg.to_api_dict() == {"role": "tool", "content": "ok", "name": "todo", "tool_call_id": "c1"}


def test_openai_client_4xx_raises_without_retry(monkeypatch):
    import httpx

    calls = {"n": 0}

    def fake_post(self, url, json=None):
        calls["n"] += 1
        return httpx.Response(401, text="unauthorized", request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx.Client, "post", fake_post)
    llm = OpenAICompatibleLLM("http://x", "key", "m")
    with pytest.raises(LLMError):
        llm.chat([Message(role="user", content="hi")], [])
    assert calls["n"] == 1  # 4xx 不重试
    llm.close()


def test_openai_client_5xx_retries_then_succeeds(monkeypatch):
    import httpx

    def fake_post(self, url, json=None):
        if self.__dict__.setdefault("_n", 0) < 2:
            self.__dict__["_n"] += 1
            return httpx.Response(500, text="oops", request=httpx.Request("POST", url))
        return httpx.Response(200, json=_payload({"content": "恢复"}), request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx.Client, "post", fake_post)
    llm = OpenAICompatibleLLM("http://x", "key", "m", retry_backoff=0)
    out = llm.chat([Message(role="user", content="hi")], [])
    assert out.content == "恢复"
    llm.close()


def test_openai_client_sends_tools_schema(monkeypatch):
    import httpx

    captured = {}

    def fake_post(self, url, json=None):
        captured["body"] = json
        return httpx.Response(200, json=_payload({"content": "ok"}), request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx.Client, "post", fake_post)
    llm = OpenAICompatibleLLM("http://x/", "key", "m")
    llm.chat([Message(role="user", content="hi")], [{"type": "function", "function": {"name": "t"}}])
    assert captured["body"]["model"] == "m"
    assert captured["body"]["tools"][0]["function"]["name"] == "t"
    llm.close()
