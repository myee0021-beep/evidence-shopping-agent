# Skills：6 个业务 SOP，两层

代码：[`skills.py`](../src/shopping_agent/skills.py)，skill 文件：[`skill_library/`](../src/shopping_agent/skill_library/)。

## 设计

整体是 **ReAct**：模型每一步看上一步的结果，决定下一步加载哪个 skill、调哪个工具。skill 不是固定流水线里的一站，
而是“做这类事的 SOP + 能用的工具”。

- **渐进式披露**：系统提示里只放 6 个 skill 的 name + description；用到时 `load_skill` 加载正文；
- **工具白名单**：加载后可用工具切换成 SKILL.md 里 `allowed-tools` 声明的那些（加上 3 个会话工具），白名单外的调用被 PreToolUse 门控拒绝。
  白名单按**调用那一刻**已加载的 skill 判断，所以同一步里可以先 `load_skill` 再调它的工具；
- **Plan 只在需要时触发**：一句话里有多个需求（多个品类）时才 `todo_write` 列计划，连续几步没更新就提醒回看。

一个 SKILL.md：

```markdown
---
name: product_profiling
description: 第一层·信息获取。需要候选商品的完整信息时用：并行拉详情、实时价格、库存……
allowed-tools: get_product_detail, get_price, get_stock
---

# 商品信息聚合

1. 对每个要看的商品，在同一步里并行调用 get_product_detail、get_price、get_stock……
```

## 6 个 skill

| 层 | skill | SOP | 依赖的 tool |
| --- | --- | --- | --- |
| 信息获取与理解 | `product_discovery` 商品发现 | 需求落成约束，召回候选；没有可推荐的就放宽软约束重找（先属性、再指定品牌，最多两次）；放宽不了就找最接近的 | `search_products` |
| 信息获取与理解 | `product_profiling` 商品信息聚合 | 同一步并行拉详情、实时价、库存；规格单位归一化（重量 g、长度 cm、时长 小时） | `get_product_detail` `get_price` `get_stock` |
| 信息获取与理解 | `review_insight` 评价分析 | 评论按方面统计好评 / 差评，得出优点（≥2 次提及、好评率 ≥70%）、高频痛点（≥2 次、≤40%）和原文出处 | `get_reviews` |
| 分析与决策 | `product_filtering` 商品筛选 | 按硬约束（品类、预算、排除品牌、有货、尺寸 / 重量 / 续航等规格范围）做确定性过滤，给证据置信度；规格缺数据标“无法确认” | `verify_evidence` `filter_by_attributes` |
| 分析与决策 | `product_comparison` 商品对比 | 多个商品按同一组维度对齐（实时价、评分、归一化规格、优点、痛点），每个维度给出谁更好 | `compare_products` |
| 分析与决策 | `product_recommendation` 商品推荐 | 在通过过滤的商品里排序（评分、用户在意方面的好评率、痛点、性价比、软偏好），给带数据的理由，展示前 3 个 | `rank_products` `show_products` |

不是 skill 的：

| 能力 | 为什么不做成 skill | 在哪 |
| --- | --- | --- |
| 追问澄清 | 不需要任何工具，信息不够时模型直接问 | 模型不加载 skill、不调商品工具，路由判为 clarify |
| 安全拦截 | 必须在进主循环之前拦，不能指望模型选对 skill | 入口门控（UserPromptSubmit 钩子） |
| 购物状态 / 长期记忆 | 每一轮都要用，是基础设施 | 会话工具 `update_shopping_state`、记忆服务、context 钩子 |

### 设计取舍（面试会问）

- **为什么 Filtering 是 skill，规则又写在代码里？** 硬约束过滤是确定性规则，不能靠模型判断“差不多符合”。
  `verify_evidence` 是代码；`show_products` 展示前按同样的规则再核验一次，模型跳过 Filtering 也推不出违规商品。
  skill 管的是“什么时候过滤、过滤完怎么办”（有可推荐的去看评价，没有就回 Discovery 放宽）。
- **为什么过滤在评价分析前面？** 先用确定性规则砍掉不满足硬约束的，只给剩下的拉评论，省调用。
- **为什么 Recommendation 和 Comparison 不自己拉评论？** 它们读 Review Insight 记在会话里的结果（`review_insight`），没跑过就不算评价分、不写口碑理由。
  skill 之间靠会话状态传结果，不互相调用，每个 skill 的工具依赖保持单一。
- **为什么价格、库存从详情里拆出来？** 详情是静态信息（可缓存），价格、库存是实时数据；拆开后 Profiling 在同一步里并发三类调用，
  推荐和预算判断只认 `get_price` 的实时价，列表价只用于检索粗筛。
- **为什么“推荐理由”里写“比预算低 30%”而不是“低 150 元”？** 回复里的“X 元”都要过价格事实校验，派生出来的差价会被当成没核验过的价格。

## 常见任务一般会用到哪些 skill

写进系统提示当参考（`skills.SOP_HINT`），**不是固定顺序**：模型每一步看结果再决定。

| 任务 | 常见顺序 |
| --- | --- |
| 找商品 | discovery -> profiling -> filtering -> review_insight -> recommendation；过滤完没有可推荐的，回到 discovery 放宽 |
| 更便宜的 | 先 `update_shopping_state(source=relative)` 把预算上限收紧到锚点价 - 1（不算用户原话，不进长期记忆），再同上 |
| 问某一个 | profiling -> filtering -> review_insight |
| 对比 | profiling -> filtering -> review_insight -> comparison |
| 信息不够 | 不加载 skill，直接问 |

规则策略（`model.RulePolicy`）第一步用 `select_task` 判断任务类型，之后每一步根据结果决定下一步。找商品时主循环里的每一步：

```
1  update_shopping_state + load_skill(product_discovery)
2  search_products
3  load_skill(product_profiling) + get_product_detail / get_price / get_stock × 5     （同一步并发 15 个）
4  load_skill(product_filtering) + verify_evidence × 5
5  看结果：有可推荐的 -> load_skill(review_insight) + get_reviews × N
           没有       -> 回到 2（load_skill(product_discovery) + 放宽一个软约束检索）
6  load_skill(product_recommendation) + rank_products
7  show_products
8  回复
```

比改造前多两步（评价分析、排序），换来推荐理由里有评论证据。单测 `test_skills_are_loaded_step_by_step_not_all_at_once` 检查每个 skill 用到时才加载、只加载一次。

## 怎么加 / 改一个 skill

1. 新建 `skill_library/<name>/SKILL.md`：`description` 写清什么时候用（模型就靠它选），`allowed-tools` 写依赖的工具；
2. 在 `skills.py` 的 `LAYERS` 里加一行（层、中文名）；
3. 新工具在 `tools.py` 注册，启动时 `check_registry` 会检查 `allowed-tools` 里的工具都已注册；
4. 改了正文先复制到 `eval/skill_versions/<新版>/`，`python eval/skill_iterate.py --versions <旧> <新>` 对比、看抽样失败，再覆盖回来；
   正文的写法只有大模型驱动时才起作用（`--model llm`），规则策略只受 `allowed-tools` 影响；
5. 在 `tests/test_skills_state.py` 加用例，在评测用例里加对话。
