# Skills：6 个 skill 的使用条件和工具依赖

代码：[`skills.py`](../src/shopping_agent/skills.py)。tool 的参数和契约见 [tools.md](tools.md)。

## tool 和 skill 的区别

| | tool | skill |
| --- | --- | --- |
| 粒度 | 一次下游调用 | 一类任务的完整处理流程 |
| 例子 | `get_product_detail` | 商品对比：拉两个商品的详情 -> 校验证据 -> 对比 -> 出结论 |
| 声明什么 | 参数 schema、是否只读 | 使用条件、依赖哪些 tool、从哪个节点进入执行图 |
| 数量 | 5 | 6 |

同一个 tool 会被多个 skill 用到：`get_product_detail` 被商品发现、相对约束、对比、追问 4 个 skill 用。
skill 决定的是“什么时候、对哪些商品”调用它。

## 6 个 skill

按优先级从上往下匹配，第一个满足条件的就是本轮的 skill（`select_skill`）。选择只看结构化状态，不调用模型。

| 优先级 | skill | 使用条件 | 依赖的 tool | 入口节点 | 没有结果时 |
| --- | --- | --- | --- | --- | --- |
| 1 | `safety_guard` 安全拦截 | 套话类意图命中（供应商、进货价、系统提示词、他人信息） | 无 | judge | — |
| 2 | `budget_refine` 相对约束 | “有没有更便宜的”，且上一轮展示过商品、已知品类 | `search_products` `get_product_detail` `verify_evidence` | retrieve | 和商品发现一样：放宽软约束 / 兜底 |
| 3 | `product_compare` 商品对比 | 要对比，且指代解析出至少 2 个商品 | `get_product_detail` `verify_evidence` `compare_products` | gather_evidence | 商品不存在 / 服务故障 -> 兜底 |
| 4 | `product_detail` 单品追问 | 追问某一个商品，且指代解析出来了 | `get_product_detail` `verify_evidence` | gather_evidence | 同上 |
| 5 | `product_discovery` 商品发现 | 要找商品，且知道品类 | `search_products` `get_product_detail` `verify_evidence` | retrieve | 放宽软约束重规划；硬约束下没有就兜底 |
| 6 | `clarify_need` 需求澄清 | 以上都不满足：没有品类，或“第二个”指不到商品 | 无 | judge | — |

为什么是这个顺序：
- 安全拦截最先，命中后不解析、不检索、不写记忆；
- “更便宜的”排在对比和追问前面：“第二个有没有更便宜的”是在第二个的基础上找更便宜的，不是追问第二个；
- 需求澄清是兜底，永远能匹配，所以每一轮一定有一个 skill。

`clarify_need` 选中时会带上原因（`missing_category` / `unresolved_reference`），回复据此问“想买哪类商品”还是“你指的是哪一个”。

## 工具依赖是强制的

执行时 harness 把当前 skill 的 tool 白名单放进 contextvars（`tracing.allowed_tools_var`），
tool 网关检查调用的 tool 在不在白名单里，不在就返回 `forbidden`，不调下游。
`judge`、`replan`、`update_memory`、`compact_context` 这几个节点的白名单是空的。

`tests/test_skills_state.py::test_every_tool_call_is_declared_by_its_skill` 对几类典型对话检查：
每一次 tool 调用都在当前 skill 的声明里。

一个例子：兜底回复里“最接近的是 X”需要再搜一次。商品发现有 `search_products`，可以搜；
商品对比没有声明它，所以对比兜底时不会去搜，而不是临时多调一个没声明的 tool。

## 每个 skill 的流程

**product_discovery**

1. `retrieve`：`search_products`，用“用户约束 - 本轮放宽的软约束”检索，列表价粗筛；
2. `gather_evidence`：对每个候选并行 `get_product_detail` -> `verify_evidence`，按详情价复核硬约束；
3. `judge`（`recovery.decide`）：有可用商品 -> 推荐（置信度低就带提示）；tool 失败 -> 按服务故障兜底；
   条件太严 -> 放宽一个软约束回到 1；放宽不了 -> 兜底并给出最接近的商品。

**budget_refine**：在 understand 里把预算上限收紧到“锚点商品详情价 - 1”（delta 的 source 是 `relative`，
不算用户原话、不进长期记忆），然后走和商品发现一样的流程。

**product_compare**：并行拉指代商品的详情和证据，再调 `compare_products`。价格按详情价，
“更便宜”“评分更高”由代码算，不让模型比大小。

**product_detail**：拉一个商品的详情和证据，回复里带上证据问题（价格冲突、信息过期、缺商家评分）。

## 加一个新 skill 要做什么

以“优惠券 / 券后价”为例：

1. 在 `tools.py` 注册新的 tool（比如 `get_vouchers`），写好参数模型、是否只读；
2. 在 `SKILLS` 里加一个 `SkillSpec`：使用条件、依赖的 tool、入口节点，放到合适的优先级；
3. 启动时 `check_registry` 会检查依赖的 tool 都已注册；
4. 在 `tests/test_skills_state.py::test_select_skill` 里加上它的匹配用例，在评测用例里加对话。
