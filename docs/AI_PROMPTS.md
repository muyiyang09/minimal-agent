# AI Prompt 与问题解决记录

> 笔试题要求提交项之一。本文记录开发过程中真实使用的 AI 提示方式（设计决策类 prompt）、
> 以及开发中遇到的问题和解决过程。开发全程使用 Trae（AI 辅助编程工具），
> 核心 Agent Runtime 为本仓库自行实现的代码。

## 一、AI 的使用方式：用 AI 思考，而不是用 AI 交卷

整个开发过程按"先想清楚、再写代码"的方式推进。每个关键决策点，
都先向 AI 提出**设计问题**，拿到多个方案与权衡后自己定夺，
而不是让 AI 一次性生成全部代码。以下是实际使用过的关键设计 Prompt。

### Prompt 1：主循环的错误哲学（agent 层）

> 在从零实现 Agent 主循环时，工具返回错误（参数非法、执行失败）应该抛异常中断会话，
> 还是把错误文本作为工具结果回填给 LLM？两种方案的适用场景分别是什么？

**结论（采纳）**：回填。Agent 与普通后端最大的区别：LLM 输出非确定，
错误是"上下文"而不是"异常"。回填后模型能基于错误信息自纠（重传参数、
换工具），比抛出后让用户重试体验好得多。异常只留给两种场景：
LLM 服务彻底不可用（返回结构化错误终止本轮）、max_turns 防死循环。
本结论落地在 `agent.py::_execute_tool` 与 `test_loop.py` 的自纠测试。

### Prompt 2：context 压缩的粒度（context 层）

> context 超预算时，按单条消息丢弃会留下孤儿 tool 消息
> （assistant.tool_calls 被删了，对应的 tool 结果还在），如何避免？

**结论（采纳）**：按"轮"整轮丢弃 —— 一轮 = 一个 user 消息连同其后所有
assistant/tool 消息。整轮删除保证 `assistant.tool_calls` 与 `tool` 结果
要么都在、要么都不在，消息序列永远合法。压缩动作放在"每次调 LLM 之前"
（召回时机），而非写入时。落地在 `context.py::build_messages`，
并有专门的孤儿检测测试 `test_budget_keeps_orphan_free_rounds`。

### Prompt 3：计算器工具的安全边界（tools 层）

> calculator 工具的参数来自 LLM 输出（不可信输入），为什么不能直接用 eval？
> 用 AST 白名单时，函数与常量如何区分？

**结论（采纳）**：eval 会执行任意 Python 代码（`__import__('os').system(...)`）。
改用 `ast.parse(mode="eval")` + 节点白名单：只放行算术运算符、字面量常量、
白名单函数（math 常用函数）；`ast.Name` 只放行数值常量（pi/e），
函数对象一律拒绝。落地在 `calculator.py`，测试覆盖 7 种注入载荷。

### Prompt 4：Session 存储的锁粒度（session 层）

> SessionStore 用进程内 dict 实现，需要加锁吗？锁在哪里加最合适？

**结论（采纳）**：锁只保护 dict 结构（增删查），不保护单个 session 内的
消息列表 —— 单窗口读写串行发生；多线程并发写同一窗口需要把锁下放到
Session 级，作为已知权衡写进 README，不提前实现。

### Prompt 5：幂等与重试（架构题第 4 题的代码呼应）

> 最小 Agent 里工具执行失败要不要自动重试？重试的依据是什么？

**结论（采纳）**：`Tool.idempotent` 标注 + 分类策略：幂等工具内部异常自动
重试一次；非幂等工具（todo 写操作）不自动重试；参数类业务错误一律不重试
（重试无意义，回填自纠）。trace 增加 `tool_retry` 事件记录重试原因。
完整论述见 `ARCHITECTURE_Q4.md`。

## 二、问题解决记录（按时间顺序）

### 问题 1：pytest 无法安装（环境）

- **现象**：`pip install pytest` 报 `No matching distribution found`。
- **原因**：当前 pip 默认源不提供 pytest。
- **解决**：`pip install pytest -i https://pypi.org/simple` 换官方源。

### 问题 2：4xx 错误被错误重试 3 次（llm.py 逻辑 bug）

- **现象**：测试 `test_openai_client_4xx_raises_without_retry` 失败，
  4xx 返回后客户端仍重试了 3 次。
- **原因**：初版把 `raise LLMError` 放在 try 块内，被外层
  `except (..., LLMError)` 捕获后进入重试循环，与"4xx 不重试"的意图矛盾。
- **解决**：重构 `chat()` 的控制流 —— 网络异常走重试分支；
  4xx（除 429）在循环内直接 raise，不落入 except；5xx/429 才退避重试。
- **教训**：把"分类"和"重试"写在同一个 try/except 里容易互相污染，
  先分类、再决定重试。

### 问题 3：calculator 拒绝常量 pi（tools 层漏洞）

- **现象**：`calculator("pi")` 抛 `unsupported expression element: Name`。
- **原因**：AST 里 `pi` 是 `ast.Name` 节点，初版白名单只处理了
  `ast.Call`（函数调用），漏掉常量名。
- **解决**：补 `ast.Name` 分支，且只放行值为 int/float 的白名单条目
  （pi/e 是 float），函数对象（callable）依然拒绝，安全边界不放松。

### 问题 4：context 预算测试的预期写错（测试修正）

- **现象**：`test_budget_drops_oldest_rounds` 失败，实际只保留了最后一轮。
- **原因**：测试数据 `"u2" * 100` 是 200 字符而非 100，三轮大小不等，
  预算 500 只够放最后一轮 —— 实现行为其实正确，是测试预期错了。
- **解决**：改用等长消息（x/y/z 各 100 字符），预算与预期对齐。

### 问题 5：孤儿检测的断言逻辑错误（测试修正）

- **现象**：`test_budget_keeps_orphan_free_rounds` 断言
  `('assistant' in roles) == ('tool' in roles)` 失败。
- **原因**：断言本身有漏洞 —— 最近一轮的 assistant 不带 tool_calls 时，
  roles 里有 assistant 而没有 tool，属于正确行为，却被断言误判为孤儿。
- **解决**：改为精确断言 `保留的 assistant.tool_calls id 集合 == 保留的
  tool_call_id 集合`，这才是"无孤儿"的正确定义。

### 问题 6：trace 耗时字段放错事件（设计修正）

- **现象**：测试断言 `tool_call` 事件有 `duration_ms`，实际是 None。
- **原因**：耗时放在 `tool_result` 上 —— 开始事件本就没有耗时，
  设计是对的，断言写错了位置。
- **解决**：修正断言指向 `tool_result`；保留 `tool_call` 作为开始事件
  （带时间戳），`tool_result` 携带耗时。

### 问题 7：飞书文档读取的认证过期（协作流程）

- **现象**：`lark-cli docs +fetch` 报 `need_user_authorization`。
- **原因**：refresh_token 过期。
- **解决**：设备码流程重新授权（生成二维码 → 用户扫码确认 →
  `auth login --device-code` 完成登录），随后成功读取题目文档。

## 三、复现校验

```bash
python -m pytest tests -q        # 61 passed
python -m examples.cli           # 交互验证（需 LLM 环境变量）
```
