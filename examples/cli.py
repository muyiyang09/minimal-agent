"""交互式命令行示例：用真实 LLM 跑 Agent。

环境变量（key 只从环境读取，绝不写进代码）：
  LLM_BASE_URL    OpenAI 兼容接口地址，如 https://api.deepseek.com/v1
  LLM_API_KEY     API key
  LLM_MODEL       模型名，如 deepseek-chat

用法：
  python -m examples.cli
  输入消息直接回车发送；/new 开新窗口（新 session）；/quit 退出。

每个窗口是一个独立 session：/new 之后再聊，之前的待办与历史互不影响。
"""

from __future__ import annotations

import os
import sys

from miniagent import Agent, AgentConfig, OpenAICompatibleLLM, SessionStore, default_registry


def main() -> None:
    base_url = os.environ.get("LLM_BASE_URL")
    api_key = os.environ.get("LLM_API_KEY")
    model = os.environ.get("LLM_MODEL", "deepseek-chat")
    if not base_url or not api_key:
        print("请先设置环境变量 LLM_BASE_URL、LLM_API_KEY（可选 LLM_MODEL）")
        sys.exit(1)

    store = SessionStore()
    agent = Agent(
        llm=OpenAICompatibleLLM(base_url=base_url, api_key=api_key, model=model),
        registry=default_registry(),
        store=store,
        config=AgentConfig(model=model),
    )
    session_id = None
    print(f"Agent 已启动（model={model}）。/new 开新窗口，/quit 退出。")
    while True:
        try:
            user_input = input(f"\n[{session_id or '新窗口'}] 你: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_input:
            continue
        if user_input == "/quit":
            break
        if user_input == "/new":
            session_id = None
            print("已开新窗口。")
            continue

        result = agent.run(session_id=session_id, user_input=user_input)
        session_id = result.session_id
        print(f"Agent: {result.answer}")
        print(f"  (轮次 {result.turns}，trace {len(result.trace)} 条)")


if __name__ == "__main__":
    main()
