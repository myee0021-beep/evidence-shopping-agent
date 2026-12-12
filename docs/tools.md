# Tools：9 个商品工具 + 4 个会话工具

代码：[`tools.py`](../src/shopping_agent/tools.py)。主循环每一步把工具列表交给模型，模型决定调哪些
（见 [architecture.md](architecture.md)）；能调哪些由当前 skill 的 `allowed-tools` 决定（见 [skills.md](skills.md)）。

面试被问“底层到底有几个 tool，参数是什么”：**9 个商品工具**（原子能力，对应下游服务，都是只读的），按 skill 分组；
另外 4 个会话工具读写当前会话的结构化状态。线上可以用 `GET /v1/tools` 拿到同样内容的 function calling schema。

| skill | tool | 作用 | 执行模式 |
| --- | --- | --- | --- |
| Product Discovery | `search_products` | 检索候选（`purpose=nearest` 时找忽略预算后最接近的） | 并行 |
| Product Profiling | `get_product_detail` | 详情页静态信息：品牌、商家、评分、属性、规格（单位已归一化） | 并行 |
| | `get_price` | 实时价格；和列表价不一致时标出来 | 并行 |
| | `get_stock` | 库存 | 并行 |
| Review Insight | `get_reviews` | 拉评论，按方面统计好评 / 差评，给优点、高频痛点和原文出处 | 并行 |
| Product Filtering | `verify_evidence` | 证据聚合 + 复核硬约束 + 置信度（确定性规则） | 并行 |
| | `filter_by_attributes` | 按属性过滤 | 并行 |
| Product Comparison | `compare_products` | 多商品按同一组维度对齐：实时价、评分、归一化规格、优点、痛点 | 并行 |
| Product Recommendation | `rank_products` | 在通过过滤的商品里排序，给带数据的理由 | 并行 |
| | `show_products` | 展示推荐：按会话约束重新核验，只展示合格的，写展示快照 | 串行 |
| 会话 | `update_shopping_state` | 把这句话的约束变化（delta）合并进购物状态；换品类时清掉上一品类的条件；新会话第一次出现品类时用长期画像预填 | 串行 |
| | `load_skill` | 加载 SKILL.md 正文，可用工具切换成它的 `allowed-tools` | 串行 |
| | `todo_write` | 写 / 更新这一轮的计划（一句话多个需求时） | 串行 |

`show_products` 写会话状态，所以算在会话工具里，但只有 Product Recommendation 能调。

## 参数

下表由 `python -m shopping_agent.tools` 生成，`tests/test_docs.py` 检查它和代码一致。

<!-- tools-table:start -->
| tool | 参数 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- | --- |
| `search_products` | `category` | str | 是 | 品类，如“蓝牙耳机” |
|  | `purpose` | str | 否 | candidates：找推荐候选；nearest：条件下没有商品时，找忽略预算后最接近的一个（默认 candidates） |
|  | `budget_min` | int \| null | 否 | 预算下限（元） |
|  | `budget_max` | int \| null | 否 | 预算上限（元），按列表价粗筛 |
|  | `brands_include` | list[str] | 否 | 只看这些品牌 |
|  | `brands_exclude` | list[str] | 否 | 不看这些品牌 |
|  | `features` | list[str] | 否 | 必须具备的属性，如“降噪” |
|  | `specs` | dict | 否 | 数值规格硬约束，单位用 g / cm / 小时，如 {"重量": {"max": 250, "unit": "g"}} |
|  | `limit` | int | 否 | 返回的候选数（≥1，≤20，默认 5） |
| `filter_by_attributes` | `product_ids` | list[str] | 是 | 待筛选的商品 ID |
|  | `features` | list[str] | 是 | 必须同时具备的属性 |
| `get_product_detail` | `product_id` | str | 是 | 商品 ID |
| `get_price` | `product_id` | str | 是 | 商品 ID |
| `get_stock` | `product_id` | str | 是 | 商品 ID |
| `get_reviews` | `product_id` | str | 是 | 商品 ID |
|  | `limit` | int | 否 | 最多取多少条评论（≥1，≤50，默认 8） |
| `verify_evidence` | `product_id` | str | 是 | 商品 ID |
|  | `constraints` | dict | 否 | 要复核的硬约束（品类、预算、品牌） |
| `compare_products` | `product_ids` | list[str] | 是 | 要对比的商品 ID（至少 2 个） |
| `rank_products` | `product_ids` | list[str] | 是 | 通过了硬约束过滤（verify_evidence 可推荐）的商品 ID（至少 1 个） |
|  | `focus` | list[str] | 否 | 用户在意的点，如“续航”“降噪”“性价比”；不传就用购物状态里的属性要求 |
| `update_shopping_state` | `ops` | list[dict] | 否 | 约束变化，每项 {op: set|unset|add|remove|reset, field, value}；field 取 category / budget_min / budget_max / brands_include / brands_exclude / features / specs。specs 是尺寸、重量、续航这类数值硬约束，value 形如 {"重量": {"max": 250, "unit": "g"}}（单位用 g / cm / 小时），按规格名合并。“还是看看索尼的 / 就要索尼”：brands_exclude remove 索尼，同时 brands_include add 索尼；换品类时只 set category，上一品类的预算、品牌、属性会自动清掉。features 只写用户要的属性（“降噪”）；“不需要降噪”是不要求，不写进 features（已有就 remove）。“有没有更便宜的”：budget_max set 成上一轮首推商品的实时价减 1（不是等于），source 用 relative |
|  | `source` | str | 否 | user：用户这句话说的；relative：由“更便宜的”这类相对说法推出来的（不进长期记忆）（默认 user） |
| `show_products` | `product_ids` | list[str] | 是 | 要推荐给用户的商品 ID，按推荐顺序（至少 1 个） |
| `load_skill` | `name` | str | 是 | skill 名，取值见系统提示里的 skill 列表 |
| `todo_write` | `items` | list[any] | 是 | 完整的待办清单（每次传全量，覆盖旧的）（至少 1 个） |
<!-- tools-table:end -->

## 返回值、下游、失败方式

| tool | 返回 `data` | 下游服务 | 只读 / 可重试 | 常见失败 |
| --- | --- | --- | --- | --- |
| `search_products` | 按相关度排序的商品 ID 列表 | 商品搜索服务（倒排 / 向量召回 + 排序） | 是 | 未知品类 -> 报错并给出可选值；服务不可用 -> `unavailable` |
| `get_product_detail` | 品牌、商家、评分、销量、属性、规格（`{value, unit, raw}`，重量 g / 长度 cm / 时长 小时） | 商品详情服务（PDP），异步 RPC | 是 | 商品不存在 -> `not_found`（不重试）；超时 -> `timeout`（重试） |
| `get_price` | 实时价、列表价、是否不一致、更新时间 | 实时价格服务 | 是 | 同上 |
| `get_stock` | 库存数、是否有货 | 库存服务 | 是 | 同上 |
| `get_reviews` | 评论条数、均分、每个方面的提及 / 好评 / 差评 / 好评率 / 原文出处、优点、高频痛点 | 评论服务 | 是 | 同上 |
| `verify_evidence` | 证据记录：`verified_price`、`in_stock`、`issues`、`coverage`、`confidence`、`violations`、`usable` | 价格 / 库存 / 店铺服务 | 是 | 商品不存在 -> `not_found` |
| `filter_by_attributes` | 具备全部属性的商品 ID | SKU / 属性服务 | 是 | — |
| `compare_products` | 每个商品的实时价、评分、库存、规格、口碑 + `cheapest` / `best_rated` / 按维度的差异 | 详情 + 证据 + 会话里的评价结果 | 是 | 少于 2 个商品 -> `invalid_args`，不调下游 |
| `rank_products` | 排好序的商品和理由；没核验过或不满足硬约束的列在 `skipped` | 证据 + 会话里的评价结果 + 软偏好 | 是 | — |

9 个都是只读的。加购、下单这类写操作如果加进来，要注册成 `idempotent=False`，网关就不会自动重试。

## 统一契约（`acall_tool`）

| 环节 | 做法 | 为什么 |
| --- | --- | --- |
| 参数 | pydantic 校验，失败返回 `invalid_args`，`attempts=0` | 模型生成的参数不可信；参数错了重试也没用 |
| PreToolUse 钩子 | 参数校验通过后依次执行：返回原因就拒绝（`error_kind=forbidden`），返回 `{"args": ...}` 就改写参数并重新校验。内置两个：`skill_allowlist_hook`（skill 没声明的 tool 不能调）、`hard_constraint_hook`（检索时补回品类和排除品牌） | 模型出错时不会乱调下游、不会丢硬约束；权限、审计、限流都能插进来（参考 Claude Code 的 PreToolUse、pi 的 `beforeToolCall`） |
| 超时 | 异步 tool 用 `asyncio.wait_for`，默认 2s，超时会**取消**协程 | 线程池版本超时后线程还在跑，会把池子占满（[Bad Case 2](bad_cases.md#bad-case-2)） |
| 重试 | 只有 `timeout` / `unavailable`、只有只读 tool 才重试；指数退避 + 抖动 | 业务错误和代码 bug 重试结果一样；写操作超时不代表没执行 |
| PostToolUse 钩子 | 执行完可以改写结果（比如字段脱敏）；内置的记录钩子把候选、证据、失败、放宽了什么写进会话状态 | 参考 Claude Code 的 PostToolUse、pi 的 `afterToolCall` |
| 并发 | 模型一步发起多个调用时按顺序分段：串行工具（`load_skill`、`update_shopping_state` 等改状态的）单独按顺序执行，相邻的并行工具成一批，用 `gather_limited`（`asyncio.gather` + 信号量，默认最多 8 个）并发。`[load_skill, 详情×5, 价格×5, 库存×5]` 是先加载 skill，再 15 个并发 | 候选多时不一次把下游打满；有副作用的不并行；加载 skill 和用它的工具可以放在同一步 |
| 返回 | `{ok, data / error, error_kind, content, latency_ms, attempts, event}`，失败不抛异常 | 编排层（`recovery.decide`）统一决定重规划、追问还是兜底 |
| 两份结果 | `data` 给代码用；`content` 是给模型看的简短中文，失败时是 `[error_kind] 错误信息` | 参考 pi 的 content / details：接 LLM 编排时 tool 结果不用塞整个 JSON |
| 观测 | 每次调用一个 span，`parent_span` 是主循环这一步的 span；`trace_id`、轮次、步骤、skill 从 contextvars 读；推 `tool_execution_start` / `tool_execution_end` 事件 | 并行调用也能还原调用树；前端能实时看到进度 |
| 暴露给模型 | `Tool.schema()` 导出 function calling 格式 | 规则编排和 LLM 编排用同一套 tool |

`error_kind` 的完整列表和重试规则在 [`recovery.py`](../src/shopping_agent/recovery.py)：

| error_kind | 含义 | 重试 | 编排层怎么处理 |
| --- | --- | --- | --- |
| `invalid_args` | 参数不合法 | 否 | LLM 编排时把错误回传给模型改参数 |
| `not_found` | 商品不存在 | 否 | 对比 / 追问 -> 兜底“没找到这个商品” |
| `timeout` | 下游超时 | 是（只读） | 重试后仍失败 -> 按服务故障兜底，不放宽约束 |
| `unavailable` | 连接失败、限流、5xx | 是（只读） | 同上 |
| `forbidden` | 被 PreToolUse 钩子拒绝（比如还没加载 skill、skill 没声明这个 tool） | 否 | 原因作为 tool 结果回给模型，模型下一步能改 |
| `unknown_tool` | 没注册的 tool | 否 | 编排 bug |
| `internal` | 其他异常 | 否 | 按服务故障兜底 |

## 同步和异步

- `get_product_detail`、`get_price`、`get_stock`、`get_reviews` 是 `async def`：模拟 RPC，用 `await asyncio.sleep` 模拟时延，可以被超时取消；
- 其他是纯计算，微秒级，网关直接调用，不开线程；
- 如果接入的下游只有同步 SDK（有阻塞 I/O），注册时设 `blocking=True`，网关用 `asyncio.to_thread` 跑。
  这种情况下超时只是“不再等”，线程本身停不下来，所以下游客户端优先选异步的。

`call_tool()` 是同步包装，给 CLI 和脚本用：当前线程没有事件循环就 `asyncio.run`；
已经在事件循环里就开一个新线程跑，并用 `copy_context()` 把 trace_id 等上下文带过去（`tracing.run_sync`）。

## 迁移到地图场景

同一套契约可以直接套用：

| 导购 tool | 地图对应 | 下游服务 |
| --- | --- | --- |
| `search_products` | POI 检索 | 地点检索、周边检索 |
| `get_product_detail` | POI 详情 | 详情、营业时间 |
| `get_reviews` | 评论分析 | 用户评价、打卡 |
| `verify_evidence` | 实时性校验 | 实时营业状态、排队、路况 |
| `compare_products` | 方案对比 | 路线规划（驾车 / 公交 / 步行）、ETA |
| — | 位置理解 | 地理编码 / 逆地理编码、绑路 |
