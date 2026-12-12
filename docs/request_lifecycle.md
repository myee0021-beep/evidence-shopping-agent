# 一个购物请求的完整链路

用一个真实请求，从 HTTP 入口一直走到商品卡片。下面的 JSON 和 trace 都是实际跑出来的
（`?debug=true` 返回本轮 trace，主循环由默认的规则策略驱动，耗时是本地模拟数据上的数字）。
架构总览见 [architecture.md](architecture.md)。

请求：

```bash
curl -s 'localhost:8000/v1/chat?debug=true' \
  -H 'content-type: application/json' -H 'X-Request-ID: req-demo-1' \
  -d '{"user_id": "u1", "query": "想买个500以内的蓝牙耳机，不要小米"}'
```

## 总览

```mermaid
sequenceDiagram
    participant C as 前端 / SDK
    participant S as server.py (FastAPI)
    participant A as service.ShoppingAgent
    participant L as loop.AgentRuntime
    participant M as 模型（RulePolicy / 大模型）
    participant T as tools.acall_tool（钩子 + 网关）
    participant D as 下游服务

    C->>S: POST /v1/chat + X-Request-ID
    S->>A: achat(req, request_id)
    A->>A: 绑定 thread_id -> user_id；按 thread_id 加锁；查幂等缓存
    A->>L: run_turn(thread_id, user_id, query, request_id)
    L->>L: 读上一轮会话快照；UserPromptSubmit 钩子（没拦截）
    loop 每一步
        L->>M: 系统提示（skill 列表 + 购物状态）+ 对话 + 工具列表
        M-->>L: 工具调用（或最终回复）
        L->>T: PreToolUse -> 执行（同一步并行）-> PostToolUse
        T->>D: 搜索 / 详情 / 价格库存
        T-->>L: tool 结果（content 给模型，data 记进会话状态）
    end
    L->>L: Stop 钩子（价格核验）-> 判定路由 -> 长期记忆 -> 清理工具历史 / 压缩 -> 存快照
    L-->>A: 会话状态
    A-->>S: ChatResponse（只取前端需要的字段）
    S-->>C: 200 + X-Request-ID
```

## 1. HTTP 入口（`server.py`）

- 中间件读 `X-Request-ID`，没有就生成一个，响应头原样带回。它同时是**链路追踪的 trace_id** 和**幂等键**；
- 请求体用 pydantic 校验：`user_id` 1–64 字符，`query` 1–500 字符，不合法直接 422，不进主循环；
- 调 `ShoppingAgent.achat()`。会话不属于这个用户时返回 404（和会话不存在是同一个 404）。

## 2. 服务层（`service.py`）

| 步骤 | 做什么 | 防什么 |
| --- | --- | --- |
| 绑定会话 | 没传 `thread_id` 就新建；第一次使用时绑定 `user_id` | 别人拿你的 thread_id 读写 |
| 按会话加锁 | 同一个 `thread_id` 的请求排队执行 | 两个请求读到同一份会话快照，后写的覆盖先写的（[Bad Case 3](bad_cases.md#bad-case-3)） |
| 幂等 | `(thread_id, request_id)` 命中缓存就直接返回上次的结果 | 客户端超时重试，同一轮执行两次 |
| 跑一轮 | `agent.ainvoke(..., {"configurable": {"thread_id", "request_id"}})` | — |
| 会话日志 | 追加一条 JSONL 记录（原话、回复、skill、路由、delta、工具调用） | 回放、审计、分叉、导出轨迹 |

## 3. 主循环（`loop.py`）

实际的 trace 回放（`python -m shopping_agent.trace` 的格式，参数和重复行有省略）。整体是 ReAct：每一步看上一步的结果再决定加载哪个 skill、调哪些工具；
同一步里可以先 `load_skill` 再调它的工具（白名单按调用那一刻的 skill 判断），方括号里是这一步开始时的 skill：

```text
  [t1] step 1  -> update_shopping_state、load_skill
  [t1]   └─ update_shopping_state({"ops": [set category=蓝牙耳机, set budget_max=500, add brands_exclude=[小米]]}) -> ok
  [t1]   └─ load_skill({"name": "product_discovery"}) -> ok
  [t1] step 2  [product_discovery] -> search_products
  [t1]   └─ search_products({"category": "蓝牙耳机", "budget_max": 500, "brands_exclude": ["小米"], "limit": 5}) -> ok
  [t1] step 3  [product_discovery] -> load_skill、(get_product_detail、get_price、get_stock) ×5
  [t1]   └─ load_skill({"name": "product_profiling"}) -> ok
  [t1]   └─ get_product_detail({"product_id": "E03"}) -> ok        ……15 个调用同一步并发
  [t1] step 4  [product_profiling] -> load_skill、verify_evidence ×5
  [t1]   └─ load_skill({"name": "product_filtering"}) -> ok
  [t1]   └─ verify_evidence({"product_id": "E03", "constraints": {...}}) -> ok   ……E13 缺货、E12 超预算，被拒
  [t1] step 5  [product_filtering] -> load_skill、get_reviews ×3          （只给通过过滤的 3 个拉评论）
  [t1] step 6  [review_insight] -> load_skill、rank_products
  [t1] step 7  [product_recommendation] -> show_products
  [t1]   └─ show_products({"product_ids": ["E03", "E04", "E06"]}) -> ok
  [t1] step 8  [product_recommendation] -> 最终回复
  [t1] = turn 5.78ms {"skill": "product_recommendation", "route": "recommend", "usable": ["E03", "E04", "E06"], "rejected": {"E13": ["out_of_stock"], "E12": ["over_budget"]}, ...}
```

### 进循环之前

- 读出这个会话上一轮结束时的快照（新会话就是空状态），重置每轮字段，`turn` 加 1；
- `UserPromptSubmit` 钩子：`guard_hook` 检查套话类意图（供应商、进货价、系统提示词、他人信息）。命中就直接回复，不调模型；
- 把用户原话追加进对话。

### 第 1 步：更新状态、加载 skill

模型（这里是规则策略）把这句话解析成一组约束变化，调用 `update_shopping_state`：
`set:category=蓝牙耳机`、`set:budget_max=500`、`add:brands_exclude=['小米']`。
工具按 [state_delta.py](../src/shopping_agent/state_delta.py) 的规则合并进会话状态；新会话第一次出现品类，还会读长期画像预填。

同一步调用 `load_skill(product_discovery)`：正文（SOP）作为工具结果进入对话，可用工具从 3 个会话工具扩展出 `search_products`。
在这之前调商品工具会被 PreToolUse 钩子拒绝。

### 第 2 步：检索（Product Discovery）

`search_products`。PreToolUse 的 `hard_constraint_hook` 会用会话状态把品类和排除品牌补回参数（模型漏传、传错都会被纠正）；
PostToolUse 把 5 个候选记进会话状态，并比较参数和约束，记录这次检索放宽了哪些软约束。

### 第 3 步：并行拉信息（Product Profiling）

加载 `product_profiling`，同一步发起 5 × (`get_product_detail`、`get_price`、`get_stock`)。主循环按顺序分段执行：
`load_skill` 是串行工具，先执行；后面 15 个并行工具成一批，用 `gather_limited`（`asyncio.gather` + 信号量，默认 8 个）并发。
详情里的规格已经归一化（“0.23kg”“480分钟”变成 230g、8 小时）。每个工具调用一个 span，parent 是这一步的 span。

给下游模拟 30ms 时延时，拉信息这一步串行 p50 371ms，并发 62ms（15 个调用、8 个并发 = 两批）；
整轮串行 524ms，并发 98ms（`python eval/run_perf.py --latency-ms 30`）。

### 第 4 步：过滤（Product Filtering）

加载 `product_filtering`，并行 `verify_evidence`：E13 缺货、E12 实时价 529 超预算（列表价 489 只用于粗筛），被拒；E03、E04、E06 可用。

规则策略调用 `recovery.decide()` 决定下一步：有可用商品、没有工具失败 -> 去看评价；
本轮有工具重试后仍失败 -> 按“服务故障”兜底，而不是放宽约束（[Bad Case 1](bad_cases.md#bad-case-1)）；
条件太严 -> 重新加载 `product_discovery`，去掉一个软约束回到检索。

### 第 5、6、7 步：评价、排序、展示（Review Insight、Product Recommendation）

只给通过过滤的 3 个商品拉评论（`get_reviews`），按方面统计好评 / 差评，记进会话状态；
`rank_products` 读这些结果排序，给每个商品带数据的理由（“评论常夸连接、佩戴”“比预算低 60%”）；
`show_products` 按会话约束**重新核验**一遍，只展示合格的，写展示快照（序号 -> 商品 ID、标题、核验价），返回渲染好的商品卡片。

### 第 8 步：最终回复

模型返回不带工具调用的文本，`Stop` 钩子检查回复里的每个价格都在证据里。通过，这一轮的循环结束。

### 循环结束后

- `render.classify_outcome` 根据这一轮实际调过的工具判定路由：`show_products` 展示了商品，置信度 1.0 ≥ 0.75 -> `recommend`；
- 长期记忆只从用户这句话的 delta 里抽事实：“不要小米”“预算 500 以内”；
- 这一轮的工具调用和结果归档到 L0（`tool_history_ref`），然后移出对话历史，只留用户原话和最终回复；
- 对话历史 147 tokens，没到预算，不压缩；
- 存这一轮的会话快照，下一轮和分叉都从这里读。

## 4. 响应

只返回前端需要的字段，trace 只有 `debug=true` 才带：

```json
{
  "request_id": "req-demo-1",
  "thread_id": "ab710f140642",
  "turn": 1,
  "skill": "product_discovery",
  "route": "recommend",
  "response": "根据你的要求，推荐这几款：\n1. 华为 FreeBuds 6i｜499 元｜……",
  "products": [
    {"ord": 1, "id": "E03", "title": "华为 FreeBuds 6i", "price": 499, "in_stock": true, "link": "https://example.com/item/E03", "notes": []},
    {"ord": 2, "id": "E04", "title": "华为 FreeBuds SE 3", "price": 199, "in_stock": true, "link": "https://example.com/item/E04", "notes": []},
    {"ord": 3, "id": "E06", "title": "索尼 WF-C510", "price": 449, "in_stock": true, "link": "https://example.com/item/E06", "notes": []}
  ],
  "notes": []
}
```

下一轮 SDK 自动带上 `thread_id`。“第一个和第三个对比一下”依次加载 `product_profiling`（两个商品的详情、实时价、库存）、
`product_filtering`（核验）、`review_insight`（评论）、`product_comparison`（`compare_products`），
结论（更便宜、评分更高、各维度谁更好）由工具算出来。

## 5. 流式版本

`POST /v1/chat/stream` 跑的是同一轮，只是把过程中的事件用 SSE 实时推出去（事件名和 pi 一致）：

```text
event: agent_start          {"thread_id": "...", "query": "第一个和第三个对比一下"}
event: turn_start           {"step": 1}
event: tool_execution_start {"tool": "update_shopping_state", ...}
event: tool_execution_end   {"tool": "update_shopping_state", "ok": true, "content": "当前约束：{...}"}
event: tool_execution_start {"tool": "load_skill", ...}
event: tool_execution_end   {"tool": "load_skill", "ok": true, ...}
event: turn_end             {"step": 1, "tool_results": [true, true]}
event: turn_start           {"step": 2}
...
event: message_end          {"role": "assistant", "content": "对比如下：...", "route": "compare"}
event: agent_end            {"response": {...和非流式接口一样的 ChatResponse...}}
```

对比这一轮一共推 27 个事件。实现：服务层把 `asyncio.Queue.put_nowait` 放进 contextvar（`tracing.sink_var`），再 `create_task` 跑这一轮；
Task 创建时复制 Context，所以主循环每一步、每次工具调用 `emit` 的事件都进这个队列。

## 面试时怎么讲（1 分钟版）

> 平台通过 HTTP 调 Agent 服务，服务层校验会话归属、同一会话加锁、request_id 幂等。
> 编排是一个 ReAct 主循环（参考 pi / Claude Code）：模型每一步看 skill 列表、购物状态和上一步的结果，决定加载哪个 skill、调哪些工具；
> 找商品一般是：写约束、加载商品发现、检索；加载信息聚合，同一步并发拉详情、价格、库存；加载筛选，并行核验硬约束；
> 只给通过的拉评论；排序给理由；最后用 show_products 展示。确定性的保证不靠模型：PreToolUse 钩子限制 skill 只能用声明的工具、把硬约束补回检索参数；
> show_products 会按会话约束重新核验；Stop 钩子检查回复里的价格都核验过。默认用规则策略驱动这个循环，
> 所以评测可复现；换成大模型是同一个循环。每一步和每次工具调用都有 span，挂在同一个 trace_id 下。
