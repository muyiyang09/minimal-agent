# miniagent —— 从零实现的最小可用 Agent Runtime

2026 后端（Agent 方向）笔试题 · Vibe Coding 部分。

核心 Agent Runtime **全部自行实现**：主循环、工具调用协议、会话管理、context 压缩，
不依赖 langgraph / openhands / openclaw 等任何 agent 框架。
唯一第三方运行时依赖是 `httpx`（HTTP 客户端，用于直连 OpenAI 兼容协议）。

> 安全提示：代码中不包含任何 LLM API key，key 只从环境变量读取。

## 一、运行方式

### 1. 安装

```bash
pip install -e .          # 运行 Agent
pip install -e ".[dev]"   # 附带测试依赖 pytest
```

### 2. 跑测试（不需要真实 LLM，全部用可编程 Mock）

```bash
python -m pytest tests -q
```

### 3. 交互式运行（接真实 LLM）

```bash
# PowerShell
$env:LLM_BASE_URL = "https://api.deepseek.com/v1"
$env:LLM_API_KEY  = "你的key"
$env:LLM_MODEL    = "deepseek-chat"

python -m examples.cli
```

```bash
# bash
export LLM_BASE_URL="https://api.deepseek.com/v1"
export LLM_API_KEY="你的key"
export LLM_MODEL="deepseek-chat"

python -m examples.cli
```

对话示例：

```
[新窗口] 你: 帮我算一下 (1+2)*3，再记一条待办
Agent: 计算结果是 9，已为你记录待办。
  (轮次 3，trace 6 条)

[窗口id] 你: /new          # 开新窗口，独立 session
[新窗口] 你: 我的待办有哪些？
Agent: 当前没有待办。      # 与上一个窗口互不影响
```

### 4. 最小代码接入

```python
from miniagent import Agent, OpenAICompatibleLLM, SessionStore, default_registry

agent = Agent(
    llm=OpenAICompatibleLLM(base_url="https://api.deepseek.com/v1",
                            api_key="...", model="deepseek-chat"),
    registry=default_registry(),
    store=SessionStore(),
)
result = agent.run(session_id="window-1", user_input="北京天气怎么样？")
print(result.answer)
print(result.trace)  # 本轮完整执行日志
```

## 二、系统设计

### 模块划分

```
src/miniagent/
├── llm.py        LLM 协议与 OpenAI 兼容客户端、输出解析（思考/工具调用/答案）
├── agent.py      Agent Runtime 主循环（核心）
├── session.py    Session 与会话存储（窗口隔离）
├── context.py    context 组装与基础压缩
├── trace.py      工具调用 trace / 执行日志
└── tools/
    ├── base.py        工具抽象（名称/描述/Schema/幂等标注）与注册表
    ├── calculator.py  AST 白名单安全计算器
    ├── search.py      mock 搜索
    ├── todo.py        session 级待办
    └── weather.py     mock 天气
```

### 主循环（agent.py）

对应笔试题要求的四步：

```
Step one   用户输入 append 进 session.messages
Step two   组装 context → 调 LLM → 解析输出：
              content      → 直接回复（最终答案）
              tool_calls   → 需要调用工具
Step three 逐个执行工具，结果回填为 tool 消息（带 tool_call_id）
Step four  回到 Step two 继续 loop；无工具调用或达到 max_turns 则结束
```

关键设计决策：

1. **LLM 客户端是协议（`LLMClient`）而不是具体类。**
   Agent 只依赖 `chat(messages, tools_schema) -> LLMOutput` 这一个方法，
   因此测试可以注入可编程 Mock，生产注入 `OpenAICompatibleLLM`。
2. **输出解析是纯函数（`parse_chat_response`）。**
   一次响应解析出三样东西：思考过程（reasoning）、工具调用（tool_calls）、
   最终答案（content）。工具参数是 JSON 字符串，解析失败**不抛异常**，
   而是把错误回填给模型，让模型自纠 —— 这是 Agent 与普通后端最大的不同：
   错误不是异常，而是上下文。
3. **所有错误都回填，而不是抛出。**
   未知工具、参数非法、工具执行失败，全部作为 tool 消息回填给 LLM，
   模型根据错误信息修正重试；`max_turns` 防止死循环，用尽后优雅终止。
4. **思考过程进 trace、进历史。** reasoning 记录在 trace 中（可观测），
   assistant 消息本身也按序留在 session 历史里（可被后续轮次参考）。

### 工具注册机制（tools/base.py）

每个工具 = 名称 + 描述 + 参数 JSON Schema + 执行函数 + 幂等标注：

```python
Tool(name="calculator", description="安全计算数学表达式…",
     parameters={"type": "object", "properties": {...}, "required": [...]},
     func=_calculate, idempotent=True)
```

注册表导出 OpenAI 兼容 tools 列表，**LLM 基于 Schema 自主决策**调用哪个工具、
传什么参数。`idempotent` 字段用于重试策略（见 [ARCHITECTURE_Q4.md](ARCHITECTURE_Q4.md)）。

### Session 管理（session.py）

- `session_id` 即窗口标识。用户 A 的窗口 1 与窗口 2 是两个独立 Session：
  各自持有 `messages`（对话历史）与 `data`（工具状态，如 todo）。
- `SessionStore` 是进程内 dict + 锁。锁只保护 dict 结构，不保护单 session 内的
  消息列表 —— 单窗口的读写串行发生；若要多线程并发写同一窗口，
  需要把锁下放到 Session 级（README 此处的权衡说明）。
- 重启进程 session 丢失；要持久化可把 Session 序列化到 Redis/DB，接口不变。

### memory 的召回时机与放置方式

**放置方式（怎么写）**：对话历史即记忆。用户输入（user）、助手回复（assistant，
含 tool_calls）、工具执行结果（tool）全部按时间顺序 append 进
`session.messages`；todo 这类结构化状态放在 `session.data`。

**召回时机（什么时候读）**：每次调用 LLM **之前**（不是用户提问时才召回，
而是每一轮 loop 都召回），由 `build_messages()` 从 session.messages 全量组装：

```
[system prompt] + [省略提示?] + [最近 N 轮完整对话]
```

**哪些信息塞进 context**：用户输入、助手回复、工具调用与结果，全部保留；
模型思考过程不单独占一条消息（避免 context 膨胀），但记录在 trace 里。
工具结果是最占空间、最值得截断的信息。

**基础压缩（context.py，两招）**：

1. 单条工具结果超 `max_tool_result_chars` → 截断（保留头尾 + 省略标记）；
2. 总长度超 `max_context_chars` → 按**轮**从旧到新整轮丢弃，并插入
   “[较早的对话因长度限制被省略]”提示。

“轮”= 一个 user 消息连同其后所有 assistant/tool 消息。整轮丢弃保证消息序列
永远合法 —— 不会出现 assistant.tool_calls 被删、对应 tool 结果还在的孤儿消息。
复杂压缩（摘要、向量召回）不在本题范围。

### 异常处理

| 场景 | 策略 |
| --- | --- |
| LLM 网络/超时/5xx | 客户端内重试（线性退避），彻底失败返回 `[错误]` 并记录 trace |
| LLM 4xx（key 错等） | 不重试，直接报错 |
| 工具参数非法 JSON / 校验失败 | 错误回填，模型自纠 |
| 未知工具名 | 错误回填 + 附可用工具列表 |
| 工具内部异常 | 幂等工具自动重试一次；非幂等不重试（避免副作用，见架构题第 4 题） |
| 模型死循环调工具 | `max_turns` 优雅终止 |

### trace 与执行日志（trace.py）

每次 `run()` 返回 `AgentResult.trace`，按序记录：

```
llm_call    → {reasoning, content, tool_calls, context_messages, context_chars}
tool_call   → {call_id, name, args}
tool_result → {call_id, name, result, duration_ms}
tool_retry  → 幂等工具自动重试的触发原因
final/error → 结束方式
```

`call_id` 把 LLM 的决策与工具执行一一对应，面试/排查时可按 id 回溯整条链。

## 三、测试说明

`tests/` 下 61 个用例，全部基于可编程 Mock LLM（`ScriptedLLM`），
不依赖网络与真实 API：

| 文件 | 覆盖 |
| --- | --- |
| test_llm.py | 输出解析（思考/工具调用/非法 JSON）、4xx 不重试、5xx 重试 |
| test_tools.py | 计算器安全求值（含注入攻击拒绝）、todo/search/weather、注册表 |
| test_loop.py | 工具调用链、错误自纠、max_turns、LLM 失败、带工具追问 |
| test_session_context.py | 双窗口隔离、历史记忆、context 截断与按轮丢弃（无孤儿） |
| test_trace_retry.py | trace 序列、幂等重试、非幂等不重试 |

## 四、提交物清单

- `src/` —— Agent 实现
- `tests/` —— 测试用例
- `examples/cli.py` —— 交互式示例
- `README.md` —— 本文档
- [docs/AI_PROMPTS.md](docs/AI_PROMPTS.md) —— AI Prompt 与问题解决记录
- [ARCHITECTURE_Q4.md](ARCHITECTURE_Q4.md) —— 架构设计题第 4 题（幂等性与重试）
