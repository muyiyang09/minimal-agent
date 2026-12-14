"""Agent Runtime 主循环（本项目核心，全部自行实现，不依赖任何 agent 框架）。

Loop 四步（对应笔试题要求）：
  Step one   接收用户输入 → append 进 session
  Step two   调 LLM，解析输出：直接回复（content）还是调用工具（tool_calls）
  Step three 逐个执行工具，结果回填为 tool 消息
  Step four  回到 Step two 继续 loop，直到无工具调用（返回最终答案）
             或达到 max_turns（优雅终止）

异常处理策略：
- LLM 调用失败：由 LLM 客户端内部重试（网络/5xx），彻底失败则终止本轮并返回错误。
- 工具参数 JSON 非法 / 参数校验失败 / 工具执行异常：
  把错误文本作为 tool 结果回填，让模型看到错误后自行修正 —— 这比抛异常更符合
  "LLM 输出非确定、需要自纠"的 Agent 场景。
- 未知工具名：同样回填错误，并附带可用工具列表。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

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
    max_turns: int = 10                       # loop 最大轮次（一轮 = 一次 LLM 调用）
    max_context_chars: int = 8000             # context 总预算（字符粗估）
    max_tool_result_chars: int = 2000         # 单条工具结果上限
    retry_idempotent_tools: bool = True       # 幂等工具遇内部异常自动重试一次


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

    # ------------------------------------------------------------------
    # 对外入口
    # ------------------------------------------------------------------
    def run(self, session_id: str | None, user_input: str) -> AgentResult:
        """处理一条用户输入。session_id 为 None 时自动开新会话。"""
        session = self.store.get_or_create(session_id)
        session.messages.append(Message(role="user", content=user_input))
        tracer = Tracer()

        for turn in range(1, self.config.max_turns + 1):
            # Step two：组装 context 并调用 LLM
            try:
                output = self._call_llm(session, turn, tracer)
            except LLMError as e:
                tracer.add(turn, "error", {"message": str(e)})
                answer = f"[错误] LLM 调用失败：{e}"
                session.messages.append(Message(role="assistant", content=answer))
                return AgentResult(answer=answer, session_id=session.id, turns=turn, trace=tracer.events)

            if output.tool_calls:
                # Step three：执行工具，结果回填
                session.messages.append(
                    Message(role="assistant", content=output.content or "", tool_calls=output.tool_calls)
                )
                for call in output.tool_calls:
                    result_text = self._execute_tool(session, call, turn, tracer)
                    session.messages.append(
                        Message(role="tool", name=call.name, tool_call_id=call.id, content=result_text)
                    )
                # Step four：继续 loop
                continue

            # 无工具调用 → 最终答案
            answer = output.content or "（模型未返回文本内容）"
            session.messages.append(Message(role="assistant", content=answer))
            tracer.add(turn, "final", {"answer": answer})
            return AgentResult(answer=answer, session_id=session.id, turns=turn, trace=tracer.events)

        # max_turns 用尽：优雅终止，把已有进展交给用户
        answer = f"[达到最大轮次 {self.config.max_turns}，任务中止]"
        session.messages.append(Message(role="assistant", content=answer))
        tracer.add(self.config.max_turns, "error", {"message": "max_turns exceeded"})
        return AgentResult(answer=answer, session_id=session.id, turns=self.config.max_turns, trace=tracer.events)

    # ------------------------------------------------------------------
    # 内部步骤
    # ------------------------------------------------------------------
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

        # 幂等工具遇内部异常自动重试一次；参数错误（ToolError）重试无意义，直接回填。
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
            except Exception as e:  # 工具实现缺陷等意外异常
                if attempt + 1 < attempts:
                    tracer.add(turn, "tool_retry", {"call_id": call.id, "name": call.name,
                                                    "reason": f"{type(e).__name__}: {e}"})
                    continue
                result = f"error: 工具内部异常 {type(e).__name__}: {e}"
                self._trace_tool(tracer, turn, call, result, t0, t0)
                return result
        return "error: 工具执行失败"  # 不可达，仅为类型完备

    @staticmethod
    def _trace_tool(tracer: Tracer, turn: int, call: ToolCall, result: str, t0: float, t1: float) -> None:
        tracer.add(turn, "tool_call", {"call_id": call.id, "name": call.name, "args": call.raw_arguments})
        tracer.add(turn, "tool_result", {"call_id": call.id, "name": call.name, "result": result},
                   duration_ms=(t1 - t0) * 1000)
