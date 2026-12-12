# 架构：pi / Claude Code 式主循环

> 通用部分（主循环、工具网关、skill、计划、权限、记忆、分流）已经抽到 `src/agent_harness/`，见 [harness.md](harness.md)。本文讲购物领域怎么用它。

代码：[`loop.py`](../src/shopping_agent/loop.py)（主循环和钩子）、[`model.py`](../src/shopping_agent/model.py)（模型）、
[`tools.py`](../src/shopping_agent/tools.py)（工具和网关）、[`skills.py`](../src/shopping_agent/skills.py) + [`skill_library/`](../src/shopping_agent/skill_library/)（SKILL.md）。

## 一句话

一个单线程主循环：模型每一步看“系统提示 + 对话 + 工具列表”，返回文本和 / 或工具调用；
有工具调用就执行，结果作为 tool 消息追加进对话，进入下一步；没有工具调用，这一轮结束。
确定性的保证（硬约束、证据、价格）不靠模型自觉，靠钩子和 `show_products`。

```mermaid
flowchart TB
    U[用户消息] --> UPS{UserPromptSubmit 钩子<br/>套话拦截}
    UPS -->|拦截| R[回复]
    UPS -->|放行| M[模型<br/>RulePolicy 或大模型]
    M -->|工具调用| PRE{PreToolUse 钩子<br/>skill 白名单 / 补回硬约束}
    PRE -->|拒绝| TR[tool 结果：错误原因]
    PRE -->|放行 / 改写参数| EX[执行<br/>同一步可并行]
    EX --> POST[PostToolUse 钩子<br/>记录候选 / 证据 / 失败]
    POST --> TR
    TR --> M
    M -->|没有工具调用| STOP{Stop 钩子<br/>价格都核验过吗}
    STOP -->|没有：反馈给模型重写一次| M
    STOP -->|通过| R
    R --> AFTER[判定路由 / 写长期记忆<br/>归档并清理本轮工具历史 / 按预算压缩]
    AFTER --> SNAP[(保存本轮会话快照)]
```

## 对应关系

| 这个项目 | pi | Claude Code |
| --- | --- | --- |
| `AgentRuntime._loop`：调模型 -> 执行工具 -> 追加结果 -> 再调模型，没有工具调用就停 | `agentLoop`：一个 turn = 一次 LLM 调用 + 它触发的工具执行 | 单线程主循环（内层：只要返回工具调用就继续；外层：一轮对话） |
| `Model` 协议：`RulePolicy` / `OpenAIModel` | `pi-ai` 统一多家模型的接口 | 模型调用层 |
| 同一步多个工具调用并行，`execution_mode=sequential` 的整批串行，结果按原顺序 | `toolExecution: parallel`，`executionMode: sequential` | 只读工具并行，写操作串行 |
| `UserPromptSubmit` 钩子：`guard_hook` | — | `UserPromptSubmit` |
| `PreToolUse` 钩子：`skill_allowlist_hook`、`hard_constraint_hook`（改写参数） | `beforeToolCall`（可拦截） | `PreToolUse`（可拦截、可改参数） |
| `PostToolUse` 钩子：记录候选、证据、失败、放宽了什么 | `afterToolCall`（可改结果） | `PostToolUse` |
| `Stop` 钩子：回复里的价格必须核验过，不通过就反馈给模型重写 | — | `Stop`（可以阻止结束、让模型继续） |
| `skill_library/*/SKILL.md` + `load_skill`：系统提示只放名字和描述，用到才加载正文 | Agent Skills | Agent Skills（渐进加载） |
| `pinned_state`：系统提示 + skill 列表 + 结构化购物状态，每一步固定注入 | `transformContext` / `convertToLlm` | 系统提示 + CLAUDE.md |
| 一轮结束后归档并清理这一轮的工具调用和结果 | 压缩（有损，完整历史在 JSONL 里） | 清理旧的工具结果、自动压缩 |
| `context.compact`：按 token 预算压缩 | compaction | auto-compact |
| `SessionStore` 每轮快照 + `SessionLog`（JSONL，`id` / `parent_id`）+ `fork` | session 树、`/fork` | 会话记录、恢复 |
| 事件：`agent_start`、`turn_start`、`tool_execution_start/end`、`turn_end`、`message_end`、`agent_end` | 同名事件 | — |
| `AGENTS.md` | `AGENTS.md` | `CLAUDE.md` |

## 两种模型，同一个循环

| | RulePolicy（默认） | OpenAIModel |
| --- | --- | --- |
| 什么时候用 | 单测、评测、回归门禁、没有 API key | `AGENT_MODEL=llm` 且配了 `LLM_API_KEY` |
| 怎么决定下一步 | 直接读结构化会话状态：规则选 skill，`recovery.decide()` 决定继续、重规划还是兜底 | 读系统提示和工具结果，自己决定 |
| 需求理解 | 规则解析；配了 key 可以用 LLM 解析器（`parser`） | 模型自己把这句话翻译成 `update_shopping_state` 的 ops |
| 确定性 | 完全确定，同样的输入同样的工具序列 | 不确定，用 `--k 3` 看 pass^3 |

RulePolicy 产出的工具调用序列和改造前的 LangGraph 执行图一一对应，所以改造后**所有分层指标和失败阶段分布都没变**，
回归门禁的基线只更新了“只提示、不拦截”的窗口 token 和时延（见下面的“代价”）。

## 不靠模型自觉的保证

| 保证 | 怎么做到 | 模型犯错时会怎样 |
| --- | --- | --- |
| 加载 skill 之前不能动商品工具；加载后只能用它声明的工具 | PreToolUse：`skill_allowlist_hook` | 返回 `forbidden` 和原因，模型下一步能看到 |
| 检索时品类和排除品牌不会丢 | PreToolUse：`hard_constraint_hook` 用会话状态改写参数 | 漏传、传错都被纠正，trace 里能看到改写后的参数 |
| 只推荐核验过的商品 | `show_products` 按会话约束（去掉本轮放宽的软约束）重新核验 | 超预算、缺货、排除品牌的 ID 被拒，只展示合格的 |
| 回复里的价格来自证据 | Stop：`fact_check` | 反馈给模型重写一次；还不对就用按证据生成的模板 |
| 服务故障不说成“没有商品” | PostToolUse 记录 `error_kind`；`classify_outcome` 判定 `service_unavailable` | 路由和回复都按服务故障处理 |
| 一轮不会无限循环 | `max_steps`（默认 20） | 用当前状态生成安全回复，记一条 `MaxSteps` |
| 套话不进循环 | UserPromptSubmit：`guard_hook` | 直接拒绝，不调模型、不调工具、不写记忆 |

`tests/test_loop.py` 用一个按脚本返回消息的假模型，逐条验证上面每一行。

## 一轮里的状态

会话状态是一个 dict（`store.SessionStore` 每轮结束存一份快照）：

| 生命周期 | 字段 |
| --- | --- |
| 跨轮保留 | `turn`、`messages`、`trace`、`constraints`、`shown`、`shown_snapshot`、`context` |
| 每轮重置 | `skill`、`focus`、`candidates`、`fetched`、`evidence`、`relaxed`、`replan_count`、`tool_errors`、`comparison`、`deltas`、`constraint_diff`、`notes`、`route`、`fallback_reason`…… |

工具和钩子通过 contextvar（`tracing.session_var`）拿到当前会话。不挂在共享的 `ToolContext` 上，
是因为服务端同时跑多个会话；放在 contextvar 里，每个请求的 Task 各有各的。
同一步并行的工具调用拿到的是同一个 dict（Context 复制是浅拷贝），这正是想要的：它们都往同一个会话里记结果。

## 代价（如实说）

| | 改造前（LangGraph 执行图） | 改造后（主循环 + 规则策略） | 说明 |
| --- | --- | --- | --- |
| 分层指标、失败阶段分布 | — | 完全相同 | 回归门禁 PASS |
| 端到端 p50（规则策略，无下游时延） | 17.5 ms | 1.9 ms | 没有执行图框架的开销 |
| 跨轮携带的平均窗口 | 302 tokens | 749 tokens（改成两层 6 个 skill、系统提示加了 SOP 参考后约 1200） | 大部分是系统提示 + skill 列表（固定前缀，可以命中 prompt cache） |
| 一轮的模型调用次数 | 0（规则）/ 1（LLM 解析） | 找商品约 8 次（改成两层 6 个 skill 后；之前约 6 次） | 换成大模型驱动时，这是主要成本：每一步都要带上系统提示和本轮的工具结果 |

大模型驱动时的成本控制：工具结果给模型的是简短的 `content` 而不是整个 JSON；同一步并行发起多个调用以减少步数；
一轮结束清理工具历史；系统提示放在最前面以便命中缓存。

## 为什么从执行图换成主循环

- **执行图**：顺序写死在边上，确定、好测，但每加一类任务都要改图；模型只能在节点里“填空”；
- **主循环**：顺序由模型决定，加一类任务就是加一个 SKILL.md 和几个工具；确定性的保证挪到钩子和工具里。

这个项目保留了两边的好处：默认用规则策略驱动，行为和执行图一样确定、可回放、可消融；
同一个循环换成大模型就能处理规则写不到的情况（口语难例上规则版端到端是 0%）。
