# Skills：6 个 SKILL.md

代码：[`skills.py`](../src/shopping_agent/skills.py)，skill 文件：[`skill_library/`](../src/shopping_agent/skill_library/)。
tool 的参数和契约见 [tools.md](tools.md)，主循环见 [architecture.md](architecture.md)。

## 格式：参考 Claude Code 的 Agent Skills

每个 skill 是一个目录，里面一个 `SKILL.md`：

```markdown
---
name: product_compare
description: 用户要对比上一轮展示过的两个或更多商品时使用（“第一个和第三个对比一下”）。
allowed-tools: get_product_detail, verify_evidence, compare_products
---

# 商品对比

1. 按展示快照把“第一个”“第三个”解析成商品 ID……
```

**渐进加载（progressive disclosure）**：

1. 系统提示里只放每个 skill 的 `name` 和 `description`，6 个加起来很短；
2. 模型判断要用哪个 skill，调用 `load_skill(name)`，这时才把正文加载进对话；
3. 同时可用工具切换成 `allowed-tools`（加上两个随时可用的会话工具 `update_shopping_state`、`load_skill`）。

和 Claude Code 的一个区别：Claude Code 里 `allowed-tools` 是“这些工具免确认就能用”；
这里是“只能用这些工具”，由 PreToolUse 钩子 `skill_allowlist_hook` 强制。导购场景里乱调下游比多问一次更糟。

## tool 和 skill 的区别

| | tool | skill |
| --- | --- | --- |
| 粒度 | 一次下游调用 | 一类任务的处理流程 |
| 形式 | Python 函数 + pydantic 参数模型 | Markdown 说明 + 工具白名单 |
| 谁来用 | 主循环执行模型发起的调用 | 模型读说明，自己决定调哪些 tool、按什么顺序 |
| 数量 | 8（5 个 Product Discovery + 3 个会话工具） | 6 |

## 6 个 skill

| 优先级 | skill | 使用条件 | allowed-tools |
| --- | --- | --- | --- |
| 1 | `safety_guard` 安全拦截 | 套话类意图（供应商、进货价、系统提示词、他人信息） | 无 |
| 2 | `budget_refine` 相对约束 | “有没有更便宜的”，且上一轮展示过商品、已知品类 | `search_products` `get_product_detail` `verify_evidence` `show_products` |
| 3 | `product_compare` 商品对比 | 要对比，且指代解析出至少 2 个商品 | `get_product_detail` `verify_evidence` `compare_products` |
| 4 | `product_detail` 单品追问 | 追问某一个商品，且指代解析出来了 | `get_product_detail` `verify_evidence` |
| 5 | `product_discovery` 商品发现 | 要找商品，且知道品类 | `search_products` `get_product_detail` `verify_evidence` `show_products` |
| 6 | `clarify_need` 需求澄清 | 以上都不满足：没有品类，或“第二个”指不到商品 | 无 |

“优先级”是规则策略（`RulePolicy`）选 skill 的顺序，写在 `skills.py` 的 `_RULES` 里；大模型驱动时不用它，模型读 description 自己选。

为什么是这个顺序：
- 安全拦截最先。实际上套话在 UserPromptSubmit 钩子里就拦下了，根本不进主循环；
- “更便宜的”排在对比和追问前面：“第二个有没有更便宜的”是在第二个的基础上找更便宜的，不是追问第二个；
- 需求澄清是兜底，永远能匹配。

## 每个 skill 的工具调用序列（规则策略的实际输出）

主循环每一步是“一次模型调用 + 它发起的工具调用”。同一步里的多个调用可以并行。

**product_discovery**（“500 以内的蓝牙耳机，不要小米”）：

| 步 | 工具调用 |
| --- | --- |
| 1 | `update_shopping_state` + `load_skill(product_discovery)` |
| 2 | `search_products` |
| 3 | `get_product_detail` × 5（并行） |
| 4 | `verify_evidence` × 5（并行） |
| 5 | `show_products`（或：放宽一个软约束，回到 `search_products`） |
| 6 | 最终回复，不带工具调用，主循环结束 |

**budget_refine**：第 1 步多一个 `update_shopping_state(source=relative)`，把预算上限收紧到锚点价 - 1（不算用户原话，不进长期记忆），之后同上。

**product_compare**：`update_shopping_state` + `load_skill` -> `get_product_detail` × 2 -> `verify_evidence` × 2 -> `compare_products` -> 最终回复。

**product_detail**：`update_shopping_state` + `load_skill` -> `get_product_detail` -> `verify_evidence` -> 最终回复。

**clarify_need**：`update_shopping_state` + `load_skill` -> 最终回复（追问）。

## 工具依赖是强制的

- 加载 skill 之前只能用 `update_shopping_state` 和 `load_skill`；
- 加载之后只能用这个 skill 的 `allowed-tools`；白名单之外的调用被 PreToolUse 钩子拒绝（`error_kind=forbidden`），不调下游；
- `tests/test_skills_state.py::test_every_tool_call_is_declared_by_its_skill` 对几类典型对话检查每一次调用。

## 加一个新 skill 要做什么

以“优惠券 / 券后价”为例：

1. 在 `tools.py` 注册新的 tool（比如 `get_vouchers`），写好参数模型、是否只读；
2. 新建 `skill_library/voucher_planning/SKILL.md`：`name`、`description`（模型靠它判断什么时候用）、`allowed-tools`、操作说明；
3. 在 `skills.py` 的 `_RULES` 里加一行：规则策略的匹配条件和优先级；
4. 启动时 `check_registry` 会检查 `allowed-tools` 里的 tool 都已注册；
5. 在 `tests/test_skills_state.py::test_select_skill` 里加匹配用例，在评测用例里加对话。
