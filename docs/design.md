# 设计说明

## 1. 状态设计

主循环、工具和钩子共享一份会话状态（dict，每轮结束由 `store.SessionStore` 存一份快照），分三层：

| 层 | 字段 | 生命周期 |
| --- | --- | --- |
| 会话层 | `turn`、`messages`、`trace` | 整个会话；`trace` 只追加，`messages` 每轮结束清理工具历史、超预算时压缩 |
| 任务层 | `constraints`、`shown`、`shown_snapshot` | 跨轮保留；约束只能通过 `update_shopping_state` 按 delta 合并 |
| 本轮 | `skill`、`clarify_reason`、`focus`、`candidates`、`fetched`、`evidence`、`relaxed`、`replan_count`、`tool_errors`、`deltas`、`route`、`fallback_reason`、`notes` | 每轮开始时重置（`loop.PER_TURN`） |

`constraints` 是这个 Agent 的核心。所有修改都走工具 `update_shopping_state`，它调用 [`state_delta.py`](../src/shopping_agent/state_delta.py) 的 `apply_delta()`：
模型只输出“这句话改了什么”（`StateDelta`，一组 `set / unset / add / remove / reset` 操作），合并规则写在代码里。

| 字段 | 合并规则 |
| --- | --- |
| `category` | 覆盖；和旧品类不同时先 `reset`（旧预算、品牌、属性对新品类没有意义） |
| `budget_min` / `budget_max` | 本轮给了就覆盖 |
| `brands_exclude` | 取并集（说过不要的，后面一直不要） |
| `brands_include` | 覆盖 |
| `features` | 取并集 |

冲突以新为准，并告诉用户：之前“只看索尼”、这轮“不要索尼” -> 从指定里去掉索尼；新的预算上限低于旧的下限 -> 去掉下限。
以前这两种情况会留下互相矛盾的约束，检索为空后再去放宽品牌限定，绕了一圈。

delta 有三种来源，只有 `user` 算用户原话、进长期记忆：

| source | 例子 |
| --- | --- |
| `user` | “500 以内，不要小米” |
| `profile` | 新会话沿用画像：不看小米 |
| `relative` | “有没有更便宜的” -> 预算上限收紧到锚点价 - 1 |

为什么用 delta 而不是让模型每轮输出完整约束：全量覆盖依赖模型把旧约束原样抄回来，漏一个字段就等于删了这个约束；
delta 只描述变化，合并是确定的纯函数，可以单测；trace 里每轮的 `deltas` 直接说明这一轮改了什么。

`shown` 记录上一次展示给用户的商品，是“第二个”“这两个”“更便宜的”这类指代的依据。

每轮还会记录两样东西：

- `constraint_diff`：用户这句话带来的约束变化（新增 / 修改 / 删除），在画像预填和“更便宜的”推导之前计算。trace 里能直接看到“有没有更便宜的”到底改了什么，长期记忆也只从它里面抽事实；
- `shown_snapshot`：展示时的快照（版本号 + 序号 → 商品 ID、标题、当时的价格），每轮固定注入上下文。“第二个”按快照解析，不受候选重排影响。

## 2. Skill 选择与路由

编排是 pi / Claude Code 式的主循环，见 [architecture.md](architecture.md)。这里讲“这一步做什么”是怎么决定的。

**选 skill**：规则策略按优先级匹配（[skills.md](skills.md)）；大模型读系统提示里每个 skill 的 description 自己选，调用 `load_skill`。

**每一步做什么**：规则策略看会话状态处在哪个阶段（检索 -> 拉详情 -> 核验 -> 决定），在“决定”这一步调用
[`recovery.decide()`](../src/shopping_agent/recovery.py)：

| 条件 | 下一步 |
| --- | --- |
| 有可用候选 | `show_products`（前 3 个） |
| 本轮有工具重试后仍失败（timeout / unavailable / internal），且没有可用候选 | 结束，按服务故障回复，**不放宽约束** |
| 没有工具失败、没有可用候选，还有软约束可放宽、次数未用完 | 去掉一个软约束，重新 `search_products` |
| 没有可用候选，且无法再放宽 | 用 `purpose=nearest` 找忽略预算后最接近的一个，核验后告诉用户 |

**一轮结束后判定路由**：[`render.classify_outcome()`](../src/shopping_agent/render.py) 只看这一轮实际发生了什么，
不管驱动的是规则还是大模型：

| 条件（按顺序） | 路由 |
| --- | --- |
| UserPromptSubmit 钩子拦截 | `guard` |
| 没调任何商品工具（信息不够，直接追问） | `clarify` |
| `show_products` 展示了商品 | `recommend`（前 3 个平均置信度 ≥ 0.75）/ `caveat` |
| 对比：指代商品都有证据，`compare_products` 成功 | `compare` |
| 追问：没检索，只对上一轮展示过的商品拉了信息，且有证据 | `detail` |
| 其他 | `fallback`（`service_unavailable` / `product_not_found` / `no_match_under_hard_constraints`） |

Retry、Re-plan、Clarify 解决的是三类不同的问题：

| 动作 | 解决什么 | 判断依据 | 在哪做 |
| --- | --- | --- | --- |
| Retry | 下游暂时不可用 | `timeout` / `unavailable`，tool 是只读的，次数没用完 | tool 网关，指数退避 + 抖动 |
| Re-plan | 条件太严 | tool 都成功了，但没有可推荐的商品，还有软约束可放宽 | 模型重新检索（规则策略按 `decide()`） |
| Clarify | 信息不够 | 没有品类；“第二个”指不到商品 | 选 skill 时 |

先判断是不是服务失败，再判断是不是条件太严。两者看起来都是“候选为空”，混在一起就会出现 [Bad Case 1](bad_cases.md#bad-case-1)。

## 3. 证据与置信度

`verify_evidence` 为每个候选生成一条证据记录（[evidence.py](../src/shopping_agent/evidence.py)）：

- `verified_price`：详情页价格优先；
- `issues`：`price_conflict`、`out_of_stock`、`stale`（超过 30 天未更新）、`missing_seller_rating`；
- `coverage`：价格、库存、商家评分、属性、更新时间五个字段的覆盖率；
- `confidence = coverage − 0.3 × 价格冲突 − 0.3 × 信息过期`；
- `violations`：按详情页价格和库存复核硬约束。只要有一项违反，`usable = False`。

## 4. 重规划

只放宽软约束，顺序是 `features` → `brands_include`，每次放宽一个，最多 2 次。放宽只体现在本轮检索的参数里（PostToolUse 钩子比较参数和约束，记进 `relaxed`），不改用户的原始约束，下一轮会重新按原始约束来。每次放宽都会写进 `notes`，在回复里告诉用户。

## 5. 记忆

| | 会话记忆 | 长期记忆 |
| --- | --- | --- |
| 实现 | `store.SessionStore`（每轮一份快照，内存） | `store.KVStore`，L0–L3 分层 |
| key | `thread_id` | `("archive" / "memory", tenant, user_id)`，L3 画像在 `("profiles", user_id)` |
| 存什么 | 整个 `AgentState`（历史超预算时被压缩成“摘要 + 最近几轮”） | L0 原话、L1 事实、L3 画像（L2 按需计算） |
| 什么时候读 | 每轮自动 | 新会话第一次出现某品类时预填约束 + 预取相关事实 |
| 什么时候写 | 每轮结束 | 每轮结束（`AgentRuntime._update_memory`），只写用户这句话的 delta 里的事实 |

生产环境会话状态建议放 Redis：每轮都要读写，对延迟敏感；可以设置 TTL，让过期会话自动清理。会话状态丢了，最多是用户再说一遍需求；用户画像这类长期数据不应该只放在 Redis 里。

细节见 [context_compression.md](context_compression.md) 和 [long_term_memory.md](long_term_memory.md)。

## 6. 可观测性

每轮的 trace 有四类记录：

| type | 内容 |
| --- | --- |
| `step` | 主循环的一步：这一步模型要调哪些工具（或给最终回复）、模型耗时、这一步工具的墙钟时间、span |
| `tool` | 一次工具调用：参数、成败、`error_kind`、重试次数、耗时、自己的 span 和 parent span（这一步的 span） |
| `hook` | 钩子拦截：UserPromptSubmit / Stop / MaxSteps |
| `turn` | 这一轮的结论：skill、delta、候选、可用 / 被拒、放宽了什么、工具失败、决策、路由、事实校验、记忆、压缩 |

trace_id（就是 HTTP 的 `X-Request-ID`）、轮次、步骤、skill、span、当前会话、tool 白名单放在 contextvars 里（[`tracing.py`](../src/shopping_agent/tracing.py)）。
`asyncio.gather` 出去的每个子 Task 复制一份 Context，所以并行的 tool 调用都能拿到这一步的 span 作为 parent，
各自设置自己的 span 又不会互相覆盖。trace_id 由服务层从 `X-Request-ID` 显式传进 `run_turn`，不依赖隐式传递。

`trace.attribute()` 根据评测失败项和轨迹，把失败归到 `understanding` / `retrieval` / `tool_call` / `evidence` / `replan` / `routing` 中的某一阶段（看评测失败项，再看 `turn` 记录），评测结束后按阶段统计。

## 7. 为什么需求理解有两套解析器

- 规则解析器：确定、零成本、零延迟，作为基线，也是 LLM 失败时的兜底；
- LLM 解析器：覆盖口语表达。用“提示词 + JSON + pydantic 校验”而不是原生 function calling，是为了兼容任何 OpenAI 接口的模型；解析失败会把错误回传给模型重试一次。

两者输出同一个 `TurnParse`，后面的合并、指代消解、决策逻辑完全一致，所以可以用同一套评测直接对比。

这两套都是规则策略（`RulePolicy`）内部的需求理解。主循环改造后多了第三种：大模型直接驱动主循环（`AgentRuntime(model=OpenAIModel(...))`），
它自己把这句话翻译成 `update_shopping_state` 的 ops、自己选 skill、自己决定调哪些工具。三种用同一套工具、钩子和评测，可以直接对比
（`python eval/run_eval.py --llm` 是 LLM 解析器，`--model llm` 是大模型驱动）。

## 8. 并发、超时与服务化

- **两种入口**：`agent.invoke()`（CLI、评测，同步，内部 `asyncio.run`）和 `agent.ainvoke()`（HTTP 服务）跑的是同一个异步主循环；
- **一步里的多个工具调用并行**：`asyncio.gather` + 信号量（`tool_concurrency`，默认 8）；有任何一个 `execution_mode="sequential"`
  的工具就整批串行（会话工具都是串行的）；结果按调用顺序追加，trace 顺序和串行一致；
- **超时能取消**：I/O 型 tool 是 `async def`，`asyncio.wait_for` 超时会取消协程（[Bad Case 2](bad_cases.md#bad-case-2)）；
- **服务层**（[`service.py`](../src/shopping_agent/service.py)）：会话归属校验、同一会话加锁串行（[Bad Case 3](bad_cases.md#bad-case-3)）、
  `request_id` 幂等、只返回前端需要的字段。

完整的请求链路见 [request_lifecycle.md](request_lifecycle.md)。
