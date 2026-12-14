# 架构设计题 · 第 4 题：Agent 的幂等性与重试设计

> 题目：LLM 输出是非确定性的，工具调用可能超时。重试一次工具调用时，怎么保证不产生副作用（比如重复下单）？如何让 agent 框架感知"这个工具是幂等的"？
>
> 本答案与本仓库的 Agent 实现互相印证：`Tool.idempotent` 字段、`_execute_tool` 的重试分支、
> `tool_retry` trace 事件、`tests/test_trace_retry.py` 三个用例即为本文的最小落地。

## 一、先把问题拆开：这里有三种"不确定性"，重试的对象是两种

直接说"工具超时了重试一下"是含糊的，实际有三个独立的不确定源：

1. **LLM 输出的不确定性**：同一份 context，让模型重新推理，它可能生成完全不同的
   tool_calls —— 连调哪个工具都可能变，更别说参数。
2. **工具执行的不确定性**：超时 ≠ 失败。请求可能根本没到达服务端，也可能已经到达
   并且**执行成功了**，只是响应丢了（下单已经下了）。
3. **网络的不可靠**：连接中断、响应丢失，客户端无从区分"没执行"和"执行了没回执"。

由此推出第一原则：**重试要分成两个层次，绝不能混为一谈**。

- **重放（replay）工具执行**：工具调用已经由 LLM 决策出来了，是一个确定性数据。
  执行失败要重试，就应该**原样重放同一个调用**（相同参数、相同幂等键），
  **而不是重新调用 LLM 让它再决策一次** —— 否则第 1 点的不确定性会把重试变成
  "换一个动作再试一次"，重复下单的风险成倍放大。
- **重新决策（re-decision）**：只有当工具**返回了业务错误**（参数不对、库存不足），
  说明决策本身错了，才把错误回填给 LLM 让它修正。这不是重试，这是自纠。

我的实现里这两者是严格分开的：`ToolError`（参数/业务错误）永远回填不重试；
只有工具内部异常才进入重试分支 —— 见 `src/miniagent/agent.py::_execute_tool`。

## 二、副作用分类：不是所有工具都怕重试

| 类别 | 例子 | 重复执行的后果 | 重试策略 |
| --- | --- | --- | --- |
| 只读（read-only） | search、weather、query | 无副作用 | 随便重试 |
| 自然幂等写 | 覆盖写、状态置位、upsert | 结果一致 | 可安全重试 |
| 非幂等写 | 下单、扣款、发消息 | **重复下单/重复扣款** | 必须配幂等键才允许重试 |

## 三、让框架感知"这个工具是幂等的"：声明式标注

框架不能靠猜，工具作者在**注册工具时声明**，框架据此决定重试行为：

```python
@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    func: ToolFunc
    idempotent: bool = True              # 读类工具默认幂等
    idempotency_key: str | None = None   # 非幂等工具：从哪个参数取业务幂等键，如 "order_no"
    max_retries: int = 2                 # 允许自动重试的次数；非幂等且无幂等键时强制为 0
```

注册时框架做一次静态校验：`idempotent=False 且 idempotency_key=None` → 直接拒绝注册或
强制 `max_retries=0`。**把"能不能重试"从运行时判断变成注册时约束**，这是框架能给的
最强保证。我的实现里 `Tool.idempotent` 就是这个标注的最小版本。

## 四、幂等键：让"重试"变成"查重"

光标注还不够。非幂等操作即使带了业务键（order_no），超时后客户端依然不知道
服务端执行了没有。标准解法是幂等键表：

1. **框架为每次工具调用生成 `call_id`**（即 OpenAI 协议里的 `tool_call_id`），
   重试同一次调用时 `call_id` 不变；
2. 执行前，用 `call_id + 业务键` 组成幂等键，写一张"执行结果表"（Redis）；
3. 服务端收到请求先查幂等键：已存在 → 直接返回首次结果（重试被吸收）；
   不存在 → 执行并写入（原子占位）；
4. 客户端超时后重试，携带**同一个幂等键**，天然安全。

Redis 落地（原子性靠 Lua/`SET NX`）：

```text
SET idem:{tool}:{order_no}:{call_id} <serialized_result> NX EX 86400
```

DB 侧用唯一索引（`UNIQUE(tool, biz_key)`）兜底：即使 Redis 过期了，重复插入也会
被唯一索引挡住，返回"已存在"即可。**两层防线**：Redis 管 24 小时内的重试窗口，
DB 唯一索引管最终正确性。

超时的另一个妙用：超时后客户端先 `GET` 幂等键 —— 命中说明上次已执行成功，
直接拿结果；未命中再重试。**结果缓存同时就是执行状态查询接口**。

## 五、重试策略矩阵（框架按标注自动选择）

| 工具标注 | 失败类型 | 框架行为 |
| --- | --- | --- |
| 只读/自然幂等 | 超时、网络、内部异常 | 自动重试 N 次，指数退避 |
| 非幂等 + 有幂等键 | 超时、网络 | 带同一幂等键重试（安全） |
| 非幂等 + 无幂等键 | 任何异常 | **不自动重试**，错误回填给 LLM 决策 |
| 任意工具 | 参数错误/业务拒绝 | 一律不重试，回填错误让 LLM 自纠 |

核心执行逻辑（与 `src/miniagent/agent.py` 对应）：

```python
def execute_tool(call: ToolCall) -> str:
    tool = registry.get(call.name)
    if not tool.idempotent and tool.idempotency_key is None:
        return tool.run(call)                      # 最危险类别：一次都不自动重试
    key = f"idem:{tool.name}:{tool.idempotency_key}:{call.id}"
    if cached := redis.get(key):
        return cached                              # 超时重试前先查：上次可能已成功
    for attempt in range(tool.max_retries + 1):
        try:
            result = tool.run(call)
            redis.set(key, result, nx=True, ex=86400)
            return result
        except TimeoutError:
            continue                               # 幂等保证下重试是安全的
    raise ToolError("tool failed after retries")
```

## 六、LLM 非确定性的应对：决策点回放

最后回到第 1 点。Agent 场景有个隐蔽陷阱：很多人重试"整个 loop"，
于是 LLM 重新推理、可能生成了**不同的工具调用**，等于重新下单。

正确做法是**决策点回放（checkpoint replay）**：

- LLM 产出的 tool_calls 一旦落定，就是决策点快照，随 assistant 消息存进 session；
- 工具执行失败重试时，从快照原样重放 —— 同 call_id、同参数、同幂等键；
- 需要"换思路"时（业务错误），才把错误回填、让 LLM 基于完整历史重新决策。

我的实现里 assistant 消息连同 tool_calls 原样存进 `session.messages`
（`agent.py` 中 `Message(role="assistant", tool_calls=output.tool_calls)`），
trace 中的 `call_id` 贯穿 `tool_call` / `tool_result` / `tool_retry` 事件，
就是这一原则的最小实现：**执行链可回溯、重试可定位到同一次决策**。

## 七、容易踩的坑（面试展开点）

1. **幂等键的选型**：用业务键（order_no），不要用随机 UUID —— 随机键每次重试都
   不同，防不了重复；业务键还能让用户端幂等（用户重按按钮）。
2. **键冲突**：不同参数算出了同一个幂等键，必须报错（409），不能静默返回旧结果。
3. **TTL 选择**：幂等键存活期要大于最大重试窗口（重试间隔总和），下单类建议 24h+。
4. **补偿（saga/退款）不能替代幂等**：补偿是"事后修"，幂等是"事前防"；
   能防就别补，补偿只在真正无法幂等的跨服务事务里兜底。
5. **重试风暴**：重试必须退避 + 抖动 + 上限，避免超时高峰期的自我雪崩；
   幂等键保证了正确性，退避保证了可用性。
6. **LLM 采样**：即便同一 context，temperature>0 也会产生不同输出 —— 这就是为什么
   重试要重放决策快照而不是重新推理；对稳定性要求高的场景可以固定 seed。
7. **框架的职责边界**：框架只负责"按标注执行重试策略 + 提供幂等键基建 + 记录
   trace"，业务正确性靠工具作者如实标注 —— 标注撒谎（把下单标成幂等），
   框架无从验证，这是设计文档要写明的信任边界。
