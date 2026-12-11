# 参考 pi 和 Claude Code 的设计

- [pi](https://github.com/badlogic/pi-mono)（MIT）：Mario Zechner 写的极简终端编程 Agent，TypeScript；
  核心是 `pi-agent-core`（agent loop、工具调用、事件）和 `pi-coding-agent`（CLI、会话、压缩、扩展）；
- Claude Code：Anthropic 的编程 Agent。单线程主循环，扩展机制是钩子、Agent Skills（SKILL.md，渐进加载）、子 Agent、MCP。

这个项目**没有复制任何代码**，用 Python 按导购场景重新实现。编排原来是 LangGraph 执行图，现在换成了参考这两者的主循环，
LangGraph 已经完全去掉。下面写清借了什么、没借什么、为什么。架构细节见 [architecture.md](architecture.md)。

## 借了什么

| 设计 | 来源 | 这个项目里的实现 |
| --- | --- | --- |
| 单线程主循环：调模型 -> 执行工具 -> 结果追加进对话 -> 再调模型，没有工具调用就结束 | pi `agentLoop`、Claude Code 主循环 | `loop.AgentRuntime._loop` |
| 统一的模型接口，换模型不换循环 | pi-ai | `model.Model`：`RulePolicy`（规则，默认）/ `OpenAIModel`（function calling） |
| 同一步多个工具调用并行，有一个是串行的就整批串行，结果按原顺序 | pi `toolExecution` / `executionMode` | `AgentRuntime._execute` + `Tool.execution_mode` |
| 生命周期钩子：UserPromptSubmit / PreToolUse / PostToolUse / Stop | Claude Code hooks；pi `beforeToolCall` / `afterToolCall` | `guard_hook`；`skill_allowlist_hook`、`hard_constraint_hook`（改写参数）；记录钩子；`fact_check` 钩子 |
| PreToolUse 在参数校验之后执行，可以拦截、可以改参数 | Claude Code PreToolUse、pi `beforeToolCall` | 网关里先校验、再跑钩子；`{"args": ...}` 改写后重新校验 |
| Stop 钩子可以不让模型结束，把原因反馈回去 | Claude Code Stop | 回复里有没核验过的价格：反馈给模型重写一次，还不对就用证据模板 |
| Agent Skills：SKILL.md（name / description / allowed-tools），系统提示只放描述，用到才加载正文 | Claude Code、pi 都支持 | `skill_library/*/SKILL.md` + `load_skill` |
| 工具结果分两份：给模型的 content、给程序的 details | pi | `content`（简短中文）/ `data`（结构化） |
| 失败也是工具结果交给模型 | pi（`isError`） | `content = "[error_kind] 原因"`，模型下一步能看到为什么被拒 |
| 事件流 | pi：`agent_start` / `turn_start` / `tool_execution_*` / `turn_end` / `message_end` / `agent_end` | 同名事件，`POST /v1/chat/stream` 用 SSE 推出去 |
| 清理旧的工具结果、按预算压缩 | Claude Code；pi compaction | 一轮结束后归档并移走这一轮的工具调用和结果；`context.compact` |
| 会话树：JSONL，每条记录 `id` / `parent_id`，可以从某一轮分叉 | pi session、`/fork` | `sessions.SessionLog` + `store.SessionStore` 每轮快照 + `POST /v1/threads/{id}/fork` |
| 公开会话数据改进模型 | pi | `python -m shopping_agent.sessions <SESSION_DIR>` 导出轨迹 |
| 项目说明文件 | pi `AGENTS.md`、Claude Code `CLAUDE.md` | [AGENTS.md](../AGENTS.md) |

## 没借什么

| 设计 | 为什么不借 |
| --- | --- |
| 只给模型 4 个通用工具（read / write / edit / bash），让模型自己写代码完成任务 | 编程场景里 bash 什么都能做；导购的能力在下游业务服务里，必须是有 schema、能校验、有权限的业务工具。让模型“自己想办法”查价格，证据层就没意义了 |
| `allowed-tools` 的语义是“免确认” | 这里改成“只能用这些”。电商里加购、下单、用券是不可逆的写操作，乱调下游比多问一次更糟 |
| 没有权限控制，建议在容器里跑（pi） | 同上，所以有 skill 白名单，写操作不自动重试 |
| steering：Agent 干活时插话，当前工具跑完就注入（pi） | 服务层是“一个请求一轮”，同一会话的新消息按 follow-up 语义排队（会话锁）。在 HTTP 场景里做 steering 需要把一轮拆成可中断的长连接，暂时不做 |
| 子 Agent（Claude Code 的 Task 工具、pi 用 tmux 起新进程） | 导购的一轮通常 5～7 步，上下文不大，隔离上下文带来的好处抵不上多一层调度。如果以后有“比价全网十个商品”这类重任务再考虑 |
| MCP（Claude Code） | 下游是固定的业务服务，用注册表里的工具更直接；接外部能力时可以把 MCP 工具包一层注册进来 |
| 会话内原地切换分支（pi `/tree`） | 会话归属、幂等缓存、会话日志都按 thread_id 组织，只做了分叉成新会话 |

## 保留了执行图时代的什么

换成主循环后，执行图的优点（确定、可测、可回放、可消融）没有丢：

- 默认用 `RulePolicy` 驱动，它产出的工具调用序列和原来的执行图一一对应，**所有分层指标和失败阶段分布与改造前完全相同**；
- 原来写在图的边上的约束（先检索、再拉详情、再核验、硬约束不放宽），现在分别在 SKILL.md 说明、PreToolUse 钩子、`show_products` 和 Stop 钩子里；
- 原来的 judge 逻辑原样保留在 `recovery.decide()`，由规则策略调用；路由判定改成看“这一轮实际调了什么工具”，规则和大模型都适用。

## 面试时怎么讲

> 编排参考了 pi 和 Claude Code：一个单线程主循环，模型每一步决定调哪些工具，结果追加进对话，没有工具调用就结束。
> skill 是 SKILL.md，系统提示里只放描述，模型用 load_skill 加载正文，同时可用工具切换成它声明的那些。
> 确定性不靠模型：PreToolUse 钩子限制工具、把硬约束补回检索参数；show_products 按会话约束重新核验；
> Stop 钩子检查回复里的价格都核验过，不对就让模型重写。默认用一个规则策略驱动这个循环，
> 它产出的工具序列和原来的执行图一样，所以回归门禁的指标完全没变；换成大模型是同一个循环。
> 没借的是 pi “只给 bash”的思路和 Claude Code 的子 Agent，原因是导购的能力在业务工具里、一轮的上下文也不大。

被追问时要能说清两者本身：pi 是 TypeScript，默认 4 个工具，会话是带 id / parentId 的 JSONL 树，有 steering 和 follow-up 两种消息队列，
刻意不做 MCP、子 Agent、plan mode、权限弹窗；Claude Code 是单线程主循环，钩子有 PreToolUse / PostToolUse / Stop / UserPromptSubmit 等，
Skills 渐进加载，子 Agent 用独立上下文。
