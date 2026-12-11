# 一个购物请求的完整链路

用一个真实请求，从 HTTP 入口一直走到商品卡片。下面的 JSON 和 trace 都是实际跑出来的
（`?debug=true` 返回本轮 trace，耗时是本地模拟数据上的数字）。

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
    participant G as LangGraph 执行图
    participant T as tools.acall_tool
    participant D as 下游服务（搜索 / 详情 / 价格库存）

    C->>S: POST /v1/chat + X-Request-ID
    S->>A: achat(req, request_id)
    A->>A: 绑定 thread_id -> user_id；按 thread_id 加锁；查幂等缓存
    A->>G: ainvoke(state, config{thread_id, request_id})
    G->>G: checkpointer 读出上一轮状态
    G->>G: understand：解析 -> delta 合并 -> 选 skill = product_discovery
    G->>T: retrieve：search_products
    T->>D: 搜索服务
    G->>T: gather_evidence：5 个候选并行 get_product_detail + verify_evidence
    T->>D: 详情服务 ×5（asyncio.gather，信号量限流）
    G->>G: judge：recovery.decide -> recommend
    G->>G: respond：商品卡片 + 事实校验 + 展示快照
    G->>G: update_memory：L0 原话 / L1 事实 / L3 画像
    G->>G: compact_context：按 token 预算决定要不要压缩
    G->>G: checkpointer 写回状态
    G-->>A: 最终状态
    A-->>S: ChatResponse（只取前端需要的字段）
    S-->>C: 200 + X-Request-ID
```

## 1. HTTP 入口（`server.py`）

- 中间件读 `X-Request-ID`，没有就生成一个，响应头原样带回。它同时是**链路追踪的 trace_id** 和**幂等键**；
- 请求体用 pydantic 校验：`user_id` 1–64 字符，`query` 1–500 字符，不合法直接 422，不进执行图；
- 调 `ShoppingAgent.achat()`。会话不属于这个用户时返回 404（和会话不存在是同一个 404）。

## 2. 服务层（`service.py`）

| 步骤 | 做什么 | 防什么 |
| --- | --- | --- |
| 绑定会话 | 没传 `thread_id` 就新建；第一次使用时绑定 `user_id` | 别人拿你的 thread_id 读写 |
| 按会话加锁 | 同一个 `thread_id` 的请求排队执行 | 两个请求读到同一份 checkpoint，后写的覆盖先写的（实测会整轮丢失，见 [Bad Case 3](bad_cases.md#bad-case-3)） |
| 幂等 | `(thread_id, request_id)` 命中缓存就直接返回上次的结果 | 客户端超时重试，同一轮执行两次 |
| 调执行图 | `graph.ainvoke(..., {"configurable": {"thread_id", "request_id"}})` | — |

`request_id` 通过 `config` 显式传进执行图，而不是依赖 contextvars 自动穿过 LangGraph：
框架内部可能换线程、换 Task，边界上显式传最稳；进了节点以后再由 `guarded()` 放进 contextvars。

## 3. 执行图（`harness.py`）

每个节点都被 `guarded()` 包了一层：计时、异常兜底、写 trace，并设置本节点的上下文
（trace_id、轮次、节点名、本节点的 span、当前 skill 和它允许调用的 tool）。

实际的 trace 回放（`python -m shopping_agent.trace` 的格式）：

```text
  [t1] understand          0.68ms {"skill": "product_discovery", "parser": "rules", "intent": "search", "constraints": {"brands_exclude": ["小米"], ...
  [t1]   └─ tool search_products({"brands_exclude": ["小米"], "brands_include": [], "features": [], "category": "蓝牙耳机", "budget_max": 500, "limit": 5}) -> ok 0.12ms
  [t1] retrieve            0.17ms {"candidates": ["E03", "E13", "E04", "E06", "E12"]}
  [t1]   └─ tool get_product_detail({"product_id": "E03"}) -> ok 0.07ms
  [t1]   └─ tool verify_evidence({"product_id": "E03", "constraints": {...}}) -> ok 0.03ms
  ...（E13、E04、E06、E12 同样各两次调用）
  [t1] gather_evidence     0.43ms {"usable": ["E03", "E04", "E06"], "rejected": {"E13": ["out_of_stock"], "E12": ["over_budget"]}, "tool_errors": []}
  [t1] judge               0.12ms {"route": "recommend", "decision": "proceed", "reason": "has_usable_candidates", "confidence": 1.0}
  [t1] respond             0.08ms {"route": "recommend", "shown": ["E03", "E04", "E06"], "fact_check": {"ok": true, "rewritten": false}}
  [t1] update_memory       0.24ms {"facts": ["add:蓝牙耳机：不要小米(long_term)", "add:蓝牙耳机：预算 500 元以内(long_term)"], ...}
  [t1] compact_context     0.11ms {"compact_status": "noop", "tokens_before": 147, "tokens_after": 147, "refs": []}
```

### understand：解析 -> delta 合并 -> 选 skill

1. 安全检查（`privacy.guard_reason`）：没命中；
2. 解析（规则解析器，配置了 LLM 就先走 LLM）：`category=蓝牙耳机, budget_max=500, brands_exclude=[小米]`；
3. 翻译成 delta 并合并（`state_delta`）：`set:category=蓝牙耳机`、`set:budget_max=500`、`add:brands_exclude=['小米']`。
   这是新会话，旧约束为空；如果是多轮，旧约束原样保留，只改 delta 里提到的字段；
4. 新会话第一次出现品类：读 L3 画像，看要不要预填（这个用户没有画像）；
5. 选 skill（`select_skill`）：意图 search + 有品类 -> `product_discovery`，入口是 `retrieve`。

### retrieve：检索

调 `search_products`，用列表价粗筛出 5 个候选。tool 事件长这样（并行的兄弟调用 `span` 各不相同，`parent_span` 都是节点的 span）：

```json
{"trace_id": "req-demo-1", "turn": 1, "node": "gather_evidence", "skill": "product_discovery",
 "type": "tool", "tool": "get_product_detail", "args": {"product_id": "E03"},
 "ok": true, "error": null, "error_kind": null, "attempts": 1, "latency_ms": 0.07,
 "span": "2a222a94", "parent_span": "cd189df1"}
```

### gather_evidence：并行拉详情、校验证据

- 5 个候选互不依赖，用 `gather_limited`（`asyncio.gather` + 信号量）并行，每个候选 `get_product_detail` -> `verify_evidence`；
- 汇总时按候选顺序排，trace 顺序和串行一致；
- 结果：E13 缺货、E12 详情价 529 超预算（列表价 489 只用于粗筛），被拒；E03、E04、E06 可用。

给详情服务模拟 30ms 时延时，串行 p50 165ms，并行 44ms（`python eval/run_perf.py --latency-ms 30`）。

### judge：决定下一步

`recovery.decide()` 看到：skill 是商品发现、3 个可用、没有 tool 失败 -> `proceed`。
前 3 个的平均置信度 1.0 ≥ 0.75，路由 `recommend`。如果本轮有 tool 失败，会走“服务故障”兜底，而不是放宽约束（[Bad Case 1](bad_cases.md#bad-case-1)）。

### respond：生成回复

- 按模板生成商品卡片，价格用详情价；
- 事实校验：回复里出现的每个价格都必须是证据层核验过的；
- 写展示快照（序号 -> 商品 ID、标题、价格），下一轮“第二个”“刚才那款多少钱”按快照解析。

### update_memory、compact_context

- 长期记忆只从用户这句话的 delta 里抽事实：“不要小米”“预算 500 以内”，作用范围是长期；
- 对话历史 147 tokens，没到预算，不压缩。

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

下一轮 SDK 自动带上 `thread_id`，“第一个和第三个对比一下”会选中 `product_compare`，从 `gather_evidence` 进入。

## 5. 流式版本

`POST /v1/chat/stream` 跑的是同一条链路，只是把过程中的事件用 SSE 实时推出去（参考 pi 的事件模型）。
上面这个请求一共推 39 个事件，开头几个（实际输出，省略了时间戳）：

```text
event: agent_start
data: {"type": "agent_start", "trace_id": "req-sse-1", "thread_id": "199d04fe8391", "query": "想买个500以内的蓝牙耳机，不要小米", ...}
event: node_start
data: {"type": "node_start", "trace_id": "req-sse-1", "turn": 1, "node": "understand", "span": "eb5a96f2", ...}
event: node_end
data: {"type": "node_end", "node": "understand", "status": "ok", "latency_ms": 0.91, "summary": {"intent": "search", "skill": "product_discovery"}, ...}
event: node_start
data: {"type": "node_start", "node": "retrieve", "skill": "product_discovery", "span": "9f34ea3a", ...}
event: tool_execution_start
data: {"type": "tool_execution_start", "node": "retrieve", "tool": "search_products", "args": {...}, ...}
event: tool_execution_end
data: {"type": "tool_execution_end", "tool": "search_products", "ok": true, "attempts": 1, "content": "找到 5 个候选：E03、E13、E04、E06、E12", ...}
...
event: agent_end
data: {"type": "agent_end", "response": {...和非流式接口一样的 ChatResponse...}}
```

实现：服务层把 `asyncio.Queue.put_nowait` 放进 contextvar（`tracing.sink_var`），再 `create_task` 跑这一轮；
Task 创建时复制 Context，所以执行图里每个节点、每次 tool 调用 `emit` 的事件都进这个队列，接口边从队列取边推。

## 面试时怎么讲（1 分钟版）

> 平台通过 HTTP 调 Agent 服务，请求带 user_id、thread_id 和 request_id。服务层先校验会话归属，
> 同一会话加锁串行，request_id 做幂等。进了执行图，understand 把这句话解析成一个增量 delta，
> 合并进结构化的购物状态，再按优先级选出 skill，比如商品发现。商品发现先调搜索拿 5 个候选，
> 然后用 asyncio 并行拉详情、校验证据：详情价超预算的、缺货的都会被拦下。judge 根据证据和
> tool 有没有失败来决定推荐、重规划、追问还是兜底，最后按详情价生成商品卡片，写长期记忆。
> 每个节点和每次 tool 调用都有 span，挂在同一个 trace_id 下，出了问题可以按 request_id 回放。
