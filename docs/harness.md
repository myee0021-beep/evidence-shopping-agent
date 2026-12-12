# 通用 Agent Harness：为什么共享、共享了什么

> 一句话：**Agent = 模型 + harness**。模型负责“下一步做什么”，harness 负责“让它能做、做得安全、做完能看清楚”。
> 这个仓库把 harness 抽成 `src/agent_harness/`，购物和截止日期提醒都是挂在上面的领域模块，由一个入口分流。

## 1. 为什么不是“每个模块一个独立 Agent”

最初（v1）购物 Agent 是一个自带执行图的独立程序：意图识别、检索、证据、决策都是图上的节点，主循环、工具调用、重试、trace、会话存储全写在购物代码里。
如果个人助理再加邮件、日程、记账，按这个思路就是再写三个独立 Agent，每个都重写一遍主循环、工具网关和会话存储。问题是：

| 问题 | 后果 |
| --- | --- |
| 同一个能力实现 N 遍 | 修一个 bug（比如超时后协程没取消、事件循环关闭后复用客户端）要改 N 处，总有漏的 |
| 门控、trace、评测口径不统一 | 一个领域有权限确认、另一个没有；一个能回放、另一个不能；指标没法横向比 |
| 入口没法统一 | 网页端一个对话框，要先知道用户想干什么才能交给对应 Agent，每个 Agent 的接口都不一样就接不起来 |
| 新领域门槛高 | 新人加一个领域得先读懂一整套执行框架 |

主流做法是**共享 harness**：pi（TypeScript 的 pi-agent-core）、Claude Code、learn-claude-code、OpenHarness 都是“一个不变的主循环 + 可插拔的工具 / skill / 钩子”。
领域差异放在工具、skill（业务 SOP）和钩子里，循环本身不动。

> 名字提醒：叫 OpenHarness / open-harness 的开源项目不止一个——HKUDS/OpenHarness 是 Python 实现的 Claude Code 风格 harness，
> `@open-harness/core` 是 TypeScript 的“可切换 harness”框架。面试时说清楚指的是哪一个。

## 2. 分层

```
agent_harness/          通用：任何领域都要的东西（不 import 任何领域代码）
├── loop.py             主循环（ReAct）+ 生命周期钩子 + 门控 + 预算
├── tools.py            工具注册表 + 调用网关（校验、超时取消、只读重试、并行、trace、PreToolUse/PostToolUse）
├── skills.py           SKILL.md 解析、渐进披露（load_skill）、allowed-tools 白名单
├── todo.py             todo_write 计划 + 每 N 步不更新就提醒
├── permissions.py      权限门控 allow / confirm / deny + “确认”授权
├── memory_files.py     四层文件记忆（global / project / user / session），通过 context 钩子加载
├── router.py           入口分流 + 主动提醒（PersonalAgent）
├── model.py            模型协议 + OpenAI 兼容 function calling（每个事件循环一个客户端）
├── tracing.py / store.py / errors.py
│
shopping_agent/         领域：购物（13 个工具、两层 6 个 skill、规则策略、证据层、约束合并、长期记忆、HTTP 服务）
deadline_agent/         领域：截止日期提醒（3 个工具、1 个 skill、规则策略，不到 250 行）
personal_agent/         组装：两个领域挂到一个 Router 上
```

第二个领域的意义是**证明复用**：截止日期 Agent 只写了工具、一个 SKILL.md、一个规则策略和组装代码，
主循环、门控、skill 加载、会话快照、trace 全部现成；删除操作需要确认，直接用了 `permission_hook`。

## 3. 主循环就是 ReAct

```python
while True:
    response = model(系统提示 + context 钩子加载的各节 + 对话, 当前可用工具)   # Reason
    if 没有工具调用:
        stop 钩子检查；不通过就把原因作为反馈让模型重写（最多 1 次）               # 输出门控
        break
    for call in tool_calls:                                                  # Act
        PreToolUse（白名单 / 权限 / 改写参数）-> 校验 -> 执行（超时、重试）-> PostToolUse
    结果追加进对话                                                            # Observe
    todo 长时间没更新就插一条提醒
    步数超过 max_steps 就兜底                                                 # 预算门控
```

Plan、Skills、记忆都不是另一套引擎，而是挂在循环上的**工具**（`todo_write`、`load_skill`）和**钩子**（`context`）。
这和 learn-claude-code 的核心观点一致：每加一个机制，主循环不变。

## 4. 上下文加载都是钩子

每一步调模型之前，`context` 钩子依次返回系统提示的一节：

| 节 | 来源 | 说明 |
| --- | --- | --- |
| skill 列表 | `SkillLibrary.catalog()` | 只放 name + description；正文等 `load_skill` 再进上下文（渐进披露） |
| 当前计划 | `todo.render` | 有 todo 时才出现 |
| 购物状态 | 购物领域钩子 | 当前约束、已放宽项、上一轮展示的商品（固定注入，不参与压缩） |
| 记忆 | `MemoryFiles.context` | 四层文件记忆，见下 |

好处：加一种上下文（比如日程、邮件摘要）= 加一个钩子，不改循环；消融也只是去掉一个钩子。

## 5. 门控（gate）

| 位置 | 门控 | 实现 | 例子 |
| --- | --- | --- | --- |
| 入口 | `user_prompt_submit` | `guard_hook`、`confirmation_hook` | 套话（问系统提示、进货价）直接拦截；“确认”把待确认的工具放行一次 |
| 工具 | PreToolUse | `skill_allowlist_hook`、`permission_hook`、`hard_constraint_hook` | skill 没声明的工具不能调；删除截止日期需要确认；模型漏传的硬约束补回去 |
| 输出 | `stop` | `fact_check` | 回复里的价格必须是证据层核验过的，不是就打回重写 |
| 预算 | `max_steps` | 循环 | 购物一轮最多 20 步，超了兜底 |

skill 白名单按**调用那一刻**已加载的 skill 判断（主循环放进 contextvar 的是一个函数，不是固定集合），
所以同一步里可以先 `load_skill` 再调它的工具；一步里的调用按顺序分段执行，串行工具（加载 skill、改状态）先做，相邻的并行工具成批并发。

门控的原则：**不靠模型自觉的保证都放在门控里**，写成代码、能单测、能在 trace 里看到被拦了什么。
被门控拦下的调用在归因里优先级最高（`skill_or_permission@<工具>`），因为后面的“路由不对”“没推荐出来”都只是它的结果。

## 6. Plan：todo_write + 定期回看

- 触发：一句话里有多个子需求（“500 以内的降噪耳机，再来一把 300 以内的机械键盘”）时，规则策略先 `todo_write` 列计划，再逐项执行；
  大模型驱动时由模型自己决定要不要写计划。
- 约束：同一时间最多一个 `in_progress`（pydantic 校验），防止模型把所有项标成进行中。
- 回看：连续 N 步没更新 todo，循环往对话里插一条提醒（learn-claude-code 的 TodoWrite 一课用 3 轮；购物每项要检索 + 详情 + 核验 + 展示，3 步会在一项中间就打断，所以设成 6，见 `config.todo_nag_every`）。
- 结果：每个品类按自己的约束判硬约束（`plan_constraints`），回复按品类分组、序号连续，后续“第四个怎么样”能指到第二个品类里的商品。

## 7. 记忆：四层

| 层 | 内容 | 谁写 | 在哪 |
| --- | --- | --- | --- |
| global | 助理身份、通用规则 | 人工 | `data/memory/global/MEMORY.md` |
| project | 领域规则（购物：品类、价格口径、硬约束） | 人工 | `data/memory/project/<领域>.md` |
| user | 用户长期偏好（L3 画像的文字版） | Agent，一轮结束时 | `MEMORY_DIR/user/<user_id>.md` |
| session | 本会话摘要（压缩后落盘） | Agent，压缩时 | `MEMORY_DIR/session/<thread>.md` |

- global / project 是只读的，代码里写这两层会抛 `PermissionError`；
- 都是**文件**：人能直接看、能改、能 diff，和 learn-claude-code / Claude Code 的 `CLAUDE.md`、压缩后落盘的思路一致；
- 购物领域另外保留结构化的 L0–L3 长期记忆（`KVStore`：原话归档 → 事实 → 偏好 → 画像，带作用范围和确认次数），
  文件层是给模型看的文字视图，结构化层是给代码做约束预填的。

还没做的：图谱化记忆（mem0 / 图数据库，把“用户—品类—品牌—预算”存成边，支持“上次买的那个牌子”这类多跳回忆）。
现在的设计里它只需要换掉 user 层的读写，`context` 钩子接口不变。

## 8. 入口分流和主动提醒

```
网页端一个对话框 -> /v1/assistant/chat -> Router
    1. 关键词打分（品类、品牌、“推荐 / 预算” -> 购物；“截止 / 投稿 / deadline” -> 截止日期）
    2. 粘性：没有领域词（“第二个怎么样”“确认”）就留在这个会话上一轮的领域
    3. 可选分类器（比如让大模型从领域描述里选）
    4. 都不中：通用回复，说明能做什么
定时任务 -> /v1/assistant/proactive -> 每个领域 Agent 的 proactive()（比如“ICLR 投稿还剩 5 天”）
```

分流放在 harness 外面一层，领域 Agent 互相不知道对方存在；共享的只有 `KVStore`（不同命名空间）。

## 9. 和参考项目的对应

| 机制 | 本仓库 | learn-claude-code | pi / Claude Code |
| --- | --- | --- | --- |
| 主循环 | `agent_harness/loop.py` | agent loop 一课 | `agentLoop` / query loop |
| 工具 + 网关 | `tools.py` | tool use 一课 | `AgentTool`、`beforeToolCall` / `afterToolCall`；PreToolUse / PostToolUse |
| 计划 | `todo.py` | TodoWrite 一课（`rounds_since_todo`） | TodoWrite |
| skill | `skills.py` | skill loading 一课 | Agent Skills（SKILL.md + `allowed-tools`） |
| 压缩 | `shopping_agent/context.py` | context compact 一课 | `/compact`、自动压缩 |
| 权限 | `permissions.py` | permission 一课 | 权限模式、确认 |
| 钩子 | `AgentHooks` | hooks 一课 | 生命周期 hooks |
| 会话树 | `shopping_agent/sessions.py` | — | pi 的 JSONL session tree |

没做的：子 Agent（上下文隔离）、后台任务、多 Agent 团队、MCP。个人助理现阶段的领域少，分流比子 Agent 简单可控；
领域变多、单个任务需要跨领域时（“查一下 deadline 前能到货的键盘”），再考虑主 Agent + 子 Agent。
