from __future__ import annotations

import time
from dataclasses import dataclass

from .context import build_messages
from .llm import LLMClient, LLMError, Message, ToolCall
from .session import Session, SessionStore
from .tools.base import ToolContext, ToolError, ToolRegistry
from .trace import Tracer, TraceEvent

DEFAULT_SYSTEM_PROMPT = (
    "你是一个乐于助人的助手。你可以使用提供的工具来完成任务：\n"
    "1. 需要计算时调用 calculator；\n"
    "2. 需要事实信息时调用 search 或 weather；\n"
    "3. 需要记录事项时调用 todo。\n"
    "工具参数必须是合法 JSON。如果工具返回 error，请根据错误信息修正参数后重试；"
    "无法修正时，向用户说明原因。"
)


@dataclass
class AgentConfig:
    model: str = "deepseek-chat"
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    max_turns: int = 10
    max_context_chars: int = 8000
    max_tool_result_chars: int = 2000
    retry_idempotent_tools: bool = True


@dataclass
class AgentResult:
    answer: str
    session_id: str
    turns: int
    trace: list[TraceEvent]


class Agent:
    def __init__(
        self,
        llm: LLMClient,
        registry: ToolRegistry,
        store: SessionStore,
        config: AgentConfig | None = None,
    ) -> None:
        self.llm = llm
        self.registry = registry
        self.store = store
        self.config = config or AgentConfig()

    def run(self, session_id: str | None, user_input: str) -> AgentResult:
        session = self.store.get_or_create(session_id)
        session.messages.append(Message(role="user", content=user_input))
        tracer = Tracer()

        for turn in range(1, self.config.max_turns + 1):
            try:
                output = self._call_llm(session, turn, tracer)
            except LLMError as e:
                tracer.add(turn, "error", {"message": str(e)})
                answer = f"[错误] LLM 调用失败：{e}"
                session.messages.append(Message(role="assistant", content=answer))
                return AgentResult(answer=answer, session_id=session.id, turns=turn, trace=tracer.events)

            if output.tool_calls:
                session.messages.append(
                    Message(role="assistant", content=output.content or "", tool_calls=output.tool_calls)
                )
                for call in output.tool_calls:
                    result_text = self._execute_tool(session, call, turn, tracer)
                    session.messages.append(
                        Message(role="tool", name=call.name, tool_call_id=call.id, content=result_text)
                    )
                continue

            answer = output.content or "（模型未返回文本内容）"
            session.messages.append(Message(role="assistant", content=answer))
            tracer.add(turn, "final", {"answer": answer})
            return AgentResult(answer=answer, session_id=session.id, turns=turn, trace=tracer.events)

        answer = f"[达到最大轮次 {self.config.max_turns}，任务中止]"
        session.messages.append(Message(role="assistant", content=answer))
        tracer.add(self.config.max_turns, "error", {"message": "max_turns exceeded"})
        return AgentResult(answer=answer, session_id=session.id, turns=self.config.max_turns, trace=tracer.events)

    def _call_llm(self, session: Session, turn: int, tracer: Tracer):
        messages = build_messages(
            self.config.system_prompt,
            session.messages,
            max_context_chars=self.config.max_context_chars,
            max_tool_result_chars=self.config.max_tool_result_chars,
        )
        t0 = time.perf_counter()
        output = self.llm.chat(messages, self.registry.to_openai_schema())
        duration_ms = (time.perf_counter() - t0) * 1000
        tracer.add(
            turn,
            "llm_call",
            {
                "reasoning": output.reasoning,
                "content": output.content,
                "tool_calls": [c.name for c in output.tool_calls],
                "context_messages": len(messages),
                "context_chars": sum(len(m.content) for m in messages),
            },
            duration_ms=duration_ms,
        )
        return output

    def _execute_tool(self, session: Session, call: ToolCall, turn: int, tracer: Tracer) -> str:
        t0 = time.perf_counter()
        tool = self.registry.get(call.name)
        if tool is None:
            result = f"error: 未知工具 {call.name!r}。可用工具：{self.registry.names()}"
            self._trace_tool(tracer, turn, call, result, t0, t0)
            return result

        if call.arguments is None:
            result = (
                "error: 工具参数不是合法 JSON，请修正后重新调用。"
                f"原始内容：{call.raw_arguments!r}"
            )
            self._trace_tool(tracer, turn, call, result, t0, t0)
            return result

        # 幂等工具遇内部异常自动重试一次；参数错误重试无意义，直接回填
        attempts = 2 if (tool.idempotent and self.config.retry_idempotent_tools) else 1
        for attempt in range(attempts):
            try:
                tool.validate(call.arguments)
                ctx = ToolContext(session_id=session.id, session_data=session.data)
                out = tool.func(ctx, **call.arguments)
                result = out if isinstance(out, str) else str(out)
                self._trace_tool(tracer, turn, call, result, t0, t0)
                return result
            except ToolError as e:
                result = f"error: {e}"
                self._trace_tool(tracer, turn, call, result, t0, t0)
                return result
            except Exception as e:
                if attempt + 1 < attempts:
                    tracer.add(turn, "tool_retry", {"call_id": call.id, "name": call.name,
                                                    "reason": f"{type(e).__name__}: {e}"})
                    continue
                result = f"error: 工具内部异常 {type(e).__name__}: {e}"
                self._trace_tool(tracer, turn, call, result, t0, t0)
                return result
        return "error: 工具执行失败"

    @staticmethod
    def _trace_tool(tracer: Tracer, turn: int, call: ToolCall, result: str, t0: float, t1: float) -> None:
        tracer.add(turn, "tool_call", {"call_id": call.id, "name": call.name, "args": call.raw_arguments})
        tracer.add(turn, "tool_result", {"call_id": call.id, "name": call.name, "result": result},
                   duration_ms=(t1 - t0) * 1000)
