# 参考 pi 的设计

[pi](https://github.com/badlogic/pi-mono)（MIT）是 Mario Zechner 写的极简终端编程 Agent，TypeScript 实现，
核心是 `pi-agent-core`（agent loop、tool 调用、事件）和 `pi-coding-agent`（CLI、会话、压缩、扩展）。

这个项目**没有复制 pi 的代码**，也没有改用它的运行时：编排仍然是 LangGraph，语言仍然是 Python。
借的是几处设计，按导购场景重新实现。下面写清借了什么、没借什么、为什么。

## 借了什么

| pi 的设计 | pi 里的样子 | 这个项目里的实现 | 为什么借 |
| --- | --- | --- | --- |
| 事件流 | `agent_start` / `turn_start` / `message_*` / `tool_execution_start` / `tool_execution_end` / `turn_end` / `agent_end`，`agent.subscribe()` 订阅 | `tracing.emit()` + `sink_var`：`agent_start` -> `node_start` / `tool_execution_start` / `tool_execution_end` / `node_end` -> `message_end` -> `agent_end`；`POST /v1/chat/stream` 用 SSE 推出去 | 前端可以实时显示“正在检索 / 正在核实 5 个商品”，不用干等整轮结束；事件和 trace 共用 trace_id 和 span |
| tool 钩子 | `beforeToolCall`（返回 `{block, reason}`）、`afterToolCall`（改写结果） | `ToolHooks(before=[...], after=[...])`；“skill 没声明的 tool 不能调”改成一个内置的 before 钩子 | 权限、审计、脱敏、限流都能插进来，不用改网关代码 |
| 钩子在参数校验之后 | `beforeToolCall` 在参数校验之后执行 | 同样：参数不合法直接返回，不调钩子 | 钩子拿到的参数一定是合法的 |
| 执行模式 | 默认并行；批内任何一个 tool 是 `executionMode: "sequential"`，整批串行；结果按原顺序 | `Tool.execution_mode`；证据聚合时检查，任何一个是 sequential 就串行；汇总按候选顺序 | 以后加“加购”这类有副作用的 tool，只要标 sequential，不用改编排 |
| content / details 分开 | tool 返回 `{content, details}`：content 给模型看，details 给 UI 和日志 | 结果里 `data` 给代码用，`content` 是给模型看的简短中文（每个 tool 有自己的 `to_content`） | 以后接 LLM 编排，tool 结果直接作为 tool message，不用把整个 JSON 塞进上下文 |
| 失败也是 tool 结果 | tool 抛错 -> 以 `isError: true` 的 tool 结果交给模型 | 失败时 `content = "[error_kind] 错误信息"`，同时保留 `error_kind` 给编排层 | 模型能看到“为什么失败”，编排层能按类型决定重试还是兜底 |
| 会话树 | JSONL 文件，每条记录有 `id` / `parentId`；`/fork` 从某条消息分出新会话 | `sessions.SessionLog`：每轮一条记录（原话、回复、skill、路由、delta、tool 调用），`id` / `parent_id`；`POST /v1/threads/{id}/fork` 从第 N 轮分出新会话；`GET .../log` 返回跨分叉点的完整路径 | 用户看完耳机去看手机，又想回到耳机那批推荐继续对比：分叉一下就行，原会话不受影响 |
| 会话日志和工作上下文分开 | 压缩是有损的，但完整历史一直在 JSONL 里 | checkpointer 存当前状态（会被压缩改写），会话日志只追加不修改 | 压缩不影响回放和审计 |
| 公开会话数据 | 把会话发布成数据集，用真实任务改进模型 | `python -m shopping_agent.sessions <SESSION_DIR>` 导出成轨迹（每轮的原话、tool 调用、回复、路由） | 可以直接作为 SFT / RL 的轨迹数据，或者做 bad case 挖掘 |
| AGENTS.md | 启动时自动读取项目里的 `AGENTS.md` | 仓库根目录加了 [AGENTS.md](../AGENTS.md)：怎么装、怎么测、加 tool / skill 的约定 | 用编程 Agent 改这个仓库时有统一的上下文 |

## 没借什么

| pi 的设计 | 为什么不借 |
| --- | --- |
| 只给 4 个通用 tool（read / write / edit / bash），让模型自己写代码完成任务 | 编程场景里 bash 什么都能做；导购场景的能力在下游服务里，必须是有 schema、有权限、能校验的业务 tool。让模型“自己想办法”查价格，就失去了证据层的意义 |
| LLM 驱动的 agent loop（每一轮由模型决定调哪个 tool） | 这个项目的决策是确定的状态机：选 skill、什么时候重试 / 重规划 / 追问都由代码判断，可测、可回放、可消融。LLM 只负责理解和措辞 |
| 没有权限确认（pi 建议在容器里跑） | 电商里加购、下单、用券是不可逆的写操作，所以有 skill 白名单，写操作不自动重试 |
| steering（Agent 干活时插话，当前 tool 跑完就注入） | pi 的一轮可以有多次 LLM 调用，插话有“插入点”；这里一个请求就是一轮，没有中间可以注入的地方。同一会话的新请求按 follow-up 语义排队（服务层的会话锁），见 [Bad Case 3](bad_cases.md#bad-case-3) |
| 会话内原地切换分支（`/tree`） | LangGraph 的 checkpoint 历史本身支持从旧 checkpoint 续跑，但会话归属、幂等缓存、会话日志都按 thread_id 组织，原地分支会让这些都变复杂。只做了分叉成新会话（对应 pi 的 `/fork`） |
| 扩展系统（TypeScript 模块注册 tool、命令、UI） | 这里的扩展点就是 tool 注册表、skill 注册表和 tool 钩子，够用；不需要插件加载机制 |

## 面试时怎么讲

> 我参考了 pi 的几处设计。pi 是一个极简的编程 Agent，我借了它的事件模型做流式输出，借了 beforeToolCall / afterToolCall
> 把 skill 白名单变成一个可插拔的钩子，借了 content 和 details 分开的 tool 结果格式，还有 JSONL 加 id / parentId 的会话树，
> 用来做分叉和导出轨迹数据。没借它“只给模型 bash、让模型自己写代码”的思路，因为导购的能力在下游业务服务里，
> 需要有 schema、能校验、有权限控制的 tool；决策也保持确定的状态机，而不是让模型决定每一步。

被追问时要能说清 pi 本身：TypeScript；默认 4 个 tool；会话是带 id / parentId 的 JSONL 树；
有 steering 和 follow-up 两种消息队列；刻意不做 MCP、子 Agent、plan mode、权限弹窗，交给扩展。
