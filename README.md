# Evidence-grounded Shopping Agent

一个基于证据做决策的多轮购物 Agent。它把用户的口语化购物需求转成结构化约束，检索候选商品，聚合并校验商品证据，再根据证据的覆盖度、冲突和置信度决定是推荐、对比、追问还是兜底。

> 个人学习项目。商品数据全部为模拟数据（`data/products.json`），链接指向 `example.com`，与任何真实平台无关。

## 现在的形态：一个共享 harness，上面挂多个领域

```
网页端一个入口 /v1/assistant/chat ──> Router（关键词 + 会话粘性 + 可选分类器）
                                        ├── 购物 Agent        （5 个商品工具、6 个 skill、证据层、约束合并、长期记忆）
                                        └── 截止日期 Agent    （3 个工具、1 个 skill；删除需确认；到期主动提醒）
                                                 │
                    都跑在 src/agent_harness/ 上：ReAct 主循环、工具网关、SKILL.md 渐进披露、
                    todo 计划 + 定期回看、门控（入口 / 工具 / 输出 / 预算）、四层文件记忆、trace
```

最初每个能力是各自的执行流程，后来把通用部分抽成 `agent_harness`，购物变成领域模块，再写一个截止日期提醒证明复用（不到 250 行）。
为什么这样拆见 [docs/harness.md](docs/harness.md)，一步步怎么迭代过来的见 [docs/iteration_story.md](docs/iteration_story.md)。

```python
from personal_agent import build_personal_agent
pa = build_personal_agent()
pa.chat("u1", "t1", "想买个500以内的蓝牙耳机，不要小米")   # -> 购物
pa.chat("u1", "t1", "第二个怎么样")                       # -> 还在购物（粘性）
pa.chat("u1", "t1", "ICLR 投稿 2027-01-30 截止")          # -> 截止日期
pa.chat("u1", "t1", "删掉 ICLR")                          # -> 要删除「ICLR」吗？回复“确认”就删。
pa.proactive("u1")                                        # -> 主动提醒快到期的事项
```

## 面试复盘

三场面试里关于这个项目暴露的问题（skill / tool 数量前后不一致、schema 放在哪、模型怎么加载 skill、冰箱尺寸场景题、记忆实时还是异步写、
LangGraph 对比、协程与 contextvars、AI 代码怎么验收、merge 和 rebase……），逐条对应到仓库里补了什么和推荐的回答：
[docs/interview_gaps.md](docs/interview_gaps.md)。面试前跑一遍：

```bash
python examples/model_view.py      # 模型每一步看到哪些工具、发出了什么 tool call（包括 load_skill）
python examples/async_basics.py    # 协程 vs 线程、contextvars 父子 Task、超时取消，结论都是 assert
```

## 解决的问题

| 问题 | 本项目的做法 |
| --- | --- |
| 复杂购物需求难以用关键词表达 | 意图识别 + 约束抽取，把品类、预算、品牌、属性转成结构化条件 |
| 多轮对话中用户约束和候选商品丢失 | 结构化工作状态 + 每轮会话快照；约束和展示快照每轮固定注入，不参与上下文压缩 |
| 长对话撑爆上下文 / 固定保留 N 轮丢约束 | 按 token 预算压缩：安全切分（不拆工具调用）、先归档再增量摘要、`recall_context` 按需取回 |
| 一次性需求污染用户画像、画像说不清来源 | L0–L3 分层长期记忆：事实带作用范围、确认次数和原话出处，覆盖而不删除 |
| 玩具数据说明不了效果 | 接入 ShoppingBench 的 250 万商品沙箱和 750 条标注任务，输出官方格式 rollout |
| 证据不足时模型直接给推荐 | 证据层统一校验价格、库存、商家、时效；不可用或低置信度的商品不推荐或带提示推荐 |
| 检索为空时只会重复调用工具 | 重规划：按顺序放宽软约束；硬约束从不自动放宽，没有结果就兜底并给出最接近的选项 |
| 服务故障被当成“没有符合条件的商品” | tool 失败带上 `error_kind` 进状态；先判断是不是服务失败（重试后如实告知），再判断是不是条件太严（才重规划） |
| 下游慢拖垮整条链路 | asyncio 并行拉详情 + 信号量限流；超时真正取消协程；只读 tool 指数退避重试，写操作不重试 |
| 多轮约束合并靠模型“抄一遍” | State Delta Merge：解析器只输出本轮变化，合并规则是确定的纯函数，冲突以新为准并告知用户 |
| 平台怎么接入 | HTTP API（FastAPI）+ Python SDK；会话归属校验、同一会话串行、`X-Request-ID` 幂等和链路追踪 |
| 用户干等整轮结束 | 参考 pi 的事件模型，`/v1/chat/stream` 用 SSE 实时推主循环每一步和每次工具调用 |
| 想回到之前那批推荐继续聊 | 参考 pi 的会话树：每轮一条带 `id` / `parent_id` 的 JSONL 记录，可以从第 N 轮分叉出新会话，也能导出成轨迹数据 |
| 出了 bad case 不知道错在哪 | 主循环每一步、每次 tool 调用都写 trace（span / parent_span / trace_id），支持按请求回放和错误归因；复盘见 [docs/bad_cases.md](docs/bad_cases.md) |
| 改了策略不知道有没有引入新问题 | 回归门禁：分层指标 + 失败阶段分布和基线逐项对比；消融表量化每个模块的贡献 |
| 用户隐私、套话、模型编造 | 记忆按用户隔离并脱敏；套话意图直接拦截；回复里的价格必须和证据层一致 |

## 架构

编排参考 [pi](https://github.com/badlogic/pi-mono) 和 Claude Code：一个单线程主循环，模型每一步决定调哪些工具，
结果追加进对话，没有工具调用就结束这一轮。确定性的保证不靠模型自觉，靠钩子和 `show_products`。详见 [docs/architecture.md](docs/architecture.md)。

```mermaid
flowchart TB
    H[HTTP /v1/chat<br/>会话归属 / 加锁 / 幂等] --> UPS{UserPromptSubmit<br/>套话拦截}
    UPS -->|放行| M[模型<br/>RulePolicy 或大模型<br/>看 skill 列表 + 购物状态]
    M -->|工具调用| PRE{PreToolUse<br/>skill 白名单<br/>补回硬约束}
    PRE --> EX[执行<br/>同一步并行]
    EX --> POST[PostToolUse<br/>记录候选 / 证据 / 失败]
    POST -->|tool 结果| M
    M -->|最终回复| STOP{Stop<br/>价格都核验过?}
    STOP -->|没有：让模型重写| M
    STOP -->|通过| AFTER[判定路由 / 长期记忆<br/>清理工具历史 / 压缩 / 存快照]
```

- **主循环**（`loop.py`）：`AgentRuntime`。`invoke()`（CLI、评测）和 `ainvoke()`（HTTP）跑同一个异步循环；一轮最多 20 步。
- **模型**（`model.py`）：默认 `RulePolicy`，规则版导购策略，确定、离线、零成本，和大模型一样每一步看结果再决定下一步；
  `AGENT_MODEL=llm` 时用 `OpenAIModel`（function calling）驱动同一个循环。
- **Skills**：6 个业务 SOP（`SKILL.md`），分两层——信息获取与理解：Product Discovery、Product Profiling、Review Insight；
  分析与决策：Product Filtering、Product Comparison、Product Recommendation。系统提示里只放描述，用到时 `load_skill` 加载正文，
  可用工具切换成它声明的那些；不是固定流水线，模型每一步看结果决定下一个用哪个（[docs/skills.md](docs/skills.md)）。
- **Tools**：9 个商品工具（检索、详情、实时价格、库存、评论、核验、属性过滤、对比、排序）+ 4 个会话工具
  （`update_shopping_state`、`load_skill`、`todo_write`、`show_products`），统一经过网关做钩子、校验、超时、重试和 trace（[docs/tools.md](docs/tools.md)）。
- **商品数据**：39 个模拟商品，带混合单位的规格（g / kg、mm / cm、小时 / 分钟）和模拟评论（`data/gen_reviews_specs.py` 生成）。
- **会话状态**：`store.SessionStore`，每轮结束存一份快照，续聊和分叉都从这里读；对话历史超过 token 预算时压缩，
  一轮结束后这一轮的工具调用和结果归档到 L0 再移出历史（[docs/context_compression.md](docs/context_compression.md)）。
- **长期记忆**：`store.KVStore`，按 `user_id` 分 L0–L3 四层。L1 事实只从用户这句话的 delta 里抽取，带作用范围、确认次数和原话出处；
  L3 画像在新会话第一次出现某个品类时预填约束（[docs/long_term_memory.md](docs/long_term_memory.md)）。
- **不依赖 Agent 框架**：唯一的硬依赖是 pydantic。

## 模块

| 模块 | 职责 |
| --- | --- |
| [`loop.py`](src/shopping_agent/loop.py) | 主循环、生命周期钩子（UserPromptSubmit / PreToolUse / PostToolUse / Stop）、并行执行、每轮收尾（路由判定、记忆、清理、压缩、快照）、消融开关 |
| [`model.py`](src/shopping_agent/model.py) | `Model` 协议；`RulePolicy`（规则策略）；`OpenAIModel`（OpenAI 兼容 function calling） |
| [`skills.py`](src/shopping_agent/skills.py) + [`skill_library/`](src/shopping_agent/skill_library/) | 6 个 SKILL.md（两层）的加载、渐进加载用的 skill 列表、工具白名单、常见任务的 SOP 参考；规则策略第一步判断任务类型 |
| [`profiling.py`](src/shopping_agent/profiling.py) | 规格单位归一化；评论按方面统计好评 / 差评，得出优点和高频痛点 |
| [`tools.py`](src/shopping_agent/tools.py) | 13 个工具 + 调用网关：PreToolUse / PostToolUse 钩子（可拦截、可改参数）、pydantic 校验、`asyncio.wait_for` 超时、只读才重试（指数退避 + 抖动）、`data` 给代码 / `content` 给模型、span 和事件；可导出 function calling schema |
| [`render.py`](src/shopping_agent/render.py) | 一轮结束时的路由判定（看实际调了哪些工具）、回复模板 |
| [`state_delta.py`](src/shopping_agent/state_delta.py) | Shopping State Delta Merge：`set / unset / add / remove / reset`，三种来源，冲突以新为准 |
| [`recovery.py`](src/shopping_agent/recovery.py) | 失败分类（`error_kind`）、工具层重试判断、`decide()`：继续 / 重规划 / 追问 / 兜底 |
| [`tracing.py`](src/shopping_agent/tracing.py) | contextvars：trace_id、轮次、步骤、skill、span、tool 白名单、当前会话、事件回调；`emit`、`run_sync` |
| [`store.py`](src/shopping_agent/store.py) | `KVStore`（长期记忆）、`SessionStore`（每轮会话快照，支持分叉） |
| [`service.py`](src/shopping_agent/service.py) / [`server.py`](src/shopping_agent/server.py) / [`client.py`](src/shopping_agent/client.py) | 服务层（会话归属、同一会话串行、幂等、响应契约、事件流、分叉）/ FastAPI / Python SDK |
| [`sessions.py`](src/shopping_agent/sessions.py) | 会话日志：只追加的 JSONL 树（`id` / `parent_id`），分叉、回放、导出轨迹 |
| [`understanding.py`](src/shopping_agent/understanding.py) | 规则版意图识别与约束抽取；约束 diff |
| [`llm.py`](src/shopping_agent/llm.py) | LLM 解析器（JSON + pydantic 校验 + 失败重试，回退规则）；`HybridParser` 规则优先、搞不定才调 LLM；LLM 摘要器 |
| [`privacy.py`](src/shopping_agent/privacy.py) | 长期记忆写入前脱敏；套话类意图识别 |
| [`retrieval.py`](src/shopping_agent/retrieval.py) | 硬约束过滤 + 相关度排序 + 收缩候选池 |
| [`evidence.py`](src/shopping_agent/evidence.py) | 证据聚合：详情页价格、库存、商家评分、信息时效；冲突 / 缺失 / 过期检测；按详情页价格复核硬约束；置信度；事实校验 |
| [`memory.py`](src/shopping_agent/memory.py) | 记忆入口：读 L3 画像 |
| [`context.py`](src/shopping_agent/context.py) | 上下文压缩：token 计数、安全切分、工具结果卸载、增量摘要、失败处理 |
| [`archive.py`](src/shopping_agent/archive.py) | L0 原文归档和 `recall_context`（grep / tail / range，按用户、会话、租户校验权限） |
| [`agent_memory/`](src/shopping_agent/agent_memory/) | L1 事实抽取（作用范围、确认阈值、覆盖链）、L2 场景、L3 画像；BM25 + 向量 + RRF 检索 |
| [`bench/`](src/shopping_agent/bench/) | ShoppingBench adapter：沙箱客户端、任务解析、券后价计算和组合求解、官方格式 rollout、本地评分 |
| [`trace.py`](src/shopping_agent/trace.py) | trace 回放（步骤、工具、钩子、每轮结论）与错误归因 |
| [`eval/run_eval.py`](eval/run_eval.py) | 分层评测（`--model llm` 用大模型驱动主循环） |
| [`eval/run_context_eval.py`](eval/run_context_eval.py) | 长对话上下文策略对比（固定 5 轮 vs 预算压缩） |
| [`eval/regression.py`](eval/regression.py) | 回归门禁：和 `eval/baselines/` 逐项对比，任何一层退步就失败 |
| [`eval/run_ablation.py`](eval/run_ablation.py) | 消融：逐个关掉结构化状态 / 证据层 / 重规划 / 长期记忆 |
| [`eval/run_perf.py`](eval/run_perf.py) | 一步里的工具调用串行 vs 并行的时延对比 |
| [`eval/skill_iterate.py`](eval/skill_iterate.py) | skill 迭代：裸工具 vs 多个 skill 版本，对比指标 + 抽样失败给人看 |
| [`eval/harvest_badcases.py`](eval/harvest_badcases.py) | bad case 回流：失败轮次去重成候选用例，人工补期望后并入评测集 |

通用 harness（`src/agent_harness/`）：

| 模块 | 职责 |
| --- | --- |
| `loop.py` | ReAct 主循环、生命周期钩子（turn_start / user_prompt_submit / context / stop / turn_end）、并行执行、步数预算、todo 提醒 |
| `tools.py` | 工具注册表和调用网关（PreToolUse / PostToolUse、校验、超时取消、只读重试、trace） |
| `skills.py` | SKILL.md 解析、`load_skill` 渐进披露、allowed-tools 白名单 |
| `todo.py` / `permissions.py` / `memory_files.py` / `router.py` | 计划、权限门控、四层文件记忆、入口分流 + 主动提醒 |

## 快速开始

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
python -m shopping_agent.cli --trace
```

### 以 HTTP 服务运行

```bash
pip install -e ".[api]"
python -m shopping_agent.server --port 8000
curl -s localhost:8000/v1/chat -H 'content-type: application/json' \
     -d '{"user_id": "u1", "query": "500以内的蓝牙耳机，不要小米"}'
```

```python
from shopping_agent.client import ShoppingAgentClient

with ShoppingAgentClient("http://localhost:8000", user_id="u1") as c:
    r = c.chat("500以内的蓝牙耳机，不要小米")      # 开新会话
    r = c.chat("第一个和第三个对比一下")            # 自动沿用 thread_id
    print(r.skill, r.route, [(p.title, p.price) for p in r.products])
```

接口：

| 方法 | 路径 | 作用 |
| --- | --- | --- |
| POST | `/v1/chat` | 一轮对话（`?debug=true` 返回本轮 trace） |
| POST | `/v1/chat/stream` | 同上，SSE 实时推事件：`agent_start`、`node_start/end`、`tool_execution_start/end`、`message_end`、`agent_end` |
| POST | `/v1/threads/{id}/fork` | 从第 N 轮分出新会话 |
| GET | `/v1/threads/{id}/log?user_id=` | 会话日志（跨分叉点的完整路径） |
| GET | `/v1/threads/{id}?user_id=` | 当前约束、展示快照 |
| GET | `/v1/tools`、`/v1/skills`、`/healthz` | tool schema、skill 声明、健康检查 |

```python
for e in c.stream("有没有更便宜的"):     # 流式
    print(e["type"], e.get("tool", ""))
c.fork(turn=1)                         # 回到第 1 轮那批推荐，开一个新分支
```

对话里输入 `/memory` 查看长期记忆（每条事实的作用范围、确认次数、出处），`/state` 查看约束和上下文压缩情况。

对话示例（规则解析器，内存记忆）：

```text
你：想买个500以内的蓝牙耳机，不要小米
助手：根据你的要求，推荐这几款：
1. 华为 FreeBuds 6i｜499 元｜评分 4.7｜华为官方旗舰店
2. 华为 FreeBuds SE 3｜199 元｜评分 4.4｜华为官方旗舰店
3. 索尼 WF-C510｜449 元｜评分 4.5｜索尼官方旗舰店

你：第一个和第三个对比一下
助手：对比如下：……更便宜：索尼 WF-C510；评分更高：华为 FreeBuds 6i

你：有没有更便宜的
助手：（在「华为 FreeBuds 6i」（499 元）的基础上找更便宜的）……
```

漫步者 X5 Pro 列表价 489 元，但详情页是 529 元；索尼 WF-C700N 缺货。这两款都进了候选池，但被证据层拦下，没有推荐出来。

### 用大模型驱动主循环

```bash
pip install -e ".[llm]"
export LLM_API_KEY=...            # 任何 OpenAI 兼容接口
export LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
export LLM_MODEL=qwen-plus
python -m shopping_agent.cli                   # 规则策略驱动，需求理解用 LLM 解析器
AGENT_MODEL=llm python -m shopping_agent.cli   # 大模型驱动整个主循环：自己选 skill、自己决定调哪些工具
python eval/run_eval.py --model llm --k 3      # 大模型驱动时的分层评测和 pass^3
```

对话里输入 `/fork 1` 可以从第 1 轮分出一个新会话。

## 在 ShoppingBench 上评测

```bash
# 需要先按 docs/shoppingbench.md 准备 ShoppingBench 并启动它的搜索服务（JDK 21）
python -m shopping_agent.bench.run --bench-dir ../ShoppingBench --task product --limit 50 --llm
python -m shopping_agent.bench.run --bench-dir ../ShoppingBench --task voucher --limit 50 --llm
```

输出官方格式的 rollout（可直接交给官方 `run_evaluate.py` 复核）、逐任务 trace 和失败归因。目前已验证解析和格式（优惠券规则 250/250、价格约束 180/183、官方 `format_reward` 全部通过），**真实 ASR 还没有跑**，见 [docs/shoppingbench.md](docs/shoppingbench.md)。

## 评测

```bash
python eval/run_eval.py                            # 基础用例：21 个对话，34 轮（结果按能力标签、品类拆分）
python eval/run_eval.py --cases cases_hard.jsonl   # 口语化难例：8 个对话
python eval/run_eval.py --llm --k 3                # LLM 解析器，每个用例跑 3 次，算 pass^3
python -m shopping_agent.trace eval/results/cases_hard/failed_traces.jsonl   # 回放失败轮次
python eval/run_context_eval.py --turns 10 20                # 长对话：固定 5 轮 vs 预算压缩（合成数据，仅验证机制）
python eval/regression.py                                    # 回归门禁：退步时退出码 1
python eval/run_ablation.py                                  # 消融表（含“裸工具 vs skill”）
python eval/skill_iterate.py --versions eval/skill_versions/v0_no_verify src/shopping_agent/skill_library   # skill 版本对比
python eval/harvest_badcases.py eval/results/cases/failed_traces.jsonl  # 失败轮次 -> 候选用例
bash eval/compare_versions.sh 1 [rules|llm]                  # 第一版 vs 第二版 skill，各自有 / 无 skill，同一批用例
python eval/run_perf.py --latency-ms 30                      # 证据聚合并行化（模拟下游时延）
python -m shopping_agent.tools                               # 重新生成 docs/tools.md 的参数表
```

消融（基础用例）：去掉证据层后端到端从 100% 掉到 57%，硬约束满足率掉到 91%；去掉结构化状态后跨轮记忆召回只剩 53%。Product Profiling 同一步并发拉详情、价格、库存，在模拟 30ms 的下游时延下，整轮 p50 从串行 524ms 降到并发 98ms，决策结果不变。完整的表和解读见 [docs/interview_followups.md](docs/interview_followups.md)。

指标分层设计，每一层回答一个问题：

| 层次 | 指标 | 回答的问题 |
| --- | --- | --- |
| 检索 | `retrieval_recall` | 该找到的商品进候选池了吗 |
| 理解 | `constraint_extraction` | 这一句话的约束抽对了吗 |
| 记忆 | `memory_recall` | 之前说过的约束，后面还在吗 |
| 工具 | `tool_call_accuracy` | 该调的 tool 调了吗，有没有失败 |
| 决策 | `route_accuracy`、`replan_accuracy` | 推荐 / 对比 / 追问 / 兜底选对了吗，放宽的约束对吗 |
| 结果 | `hard_constraint_satisfaction` | 推荐出来的商品真的满足硬约束吗（按详情页价格算） |
| 端到端 | `pass@1`、`pass^k` | 整段对话成功了吗；多跑几次是不是每次都成功 |
| 性能 | 端到端、模型每一步、每个工具的 p50 / p95 时延 | 慢在哪 |

当前结果（规则解析器）：

| 用例集 | 约束抽取 | 记忆召回 | 硬约束满足 | 路由准确率 | 端到端 pass@1 |
| --- | --- | --- | --- | --- | --- |
| 基础用例 `cases.jsonl` | 100% | 100% | 100% | 100% | 100% |
| 口语难例 `cases_hard.jsonl` | 14% | — | 100% | 80% | 0% |

基础用例是和规则一起写的，满分只说明链路是通的，不说明泛化能力。难例覆盖中文数字（“两千”“五百块”）、“3k”、口语化排除（“别给我推小米家的”“不是苹果的”）、否定属性（“不需要降噪”）、按品牌指代（“那个华为的”）、“最后一个”。规则版在这些上几乎全错，错误归因显示 6/8 出在理解阶段，这正是接入 LLM 解析器要解决的问题。

值得注意的一点：难例里“别给我推小米家的耳机”被规则解析成了**指定**小米，推荐结果全是小米，但硬约束满足率仍是 100%，因为它满足的是被理解错的约束。所以只看结果层指标是不够的，必须同时评测理解层。

## 关键设计决策

- **硬约束和软约束分开**：品类、预算、排除品牌是硬约束，重规划时从不自动放宽；属性和指定品牌是软约束，按顺序放宽，并告诉用户放宽了什么。
- **列表价只用于粗筛，详情价才算数**：检索阶段用列表价过滤，证据层用详情价复核。价格冲突的商品会被重新判断是否超预算。
- **关键约束不参与摘要**：约束和展示快照放在结构化 state 里，每轮原样注入，不依赖对话历史，也就不会被上下文压缩丢掉。
- **压缩宁可不压，也不压错**：切点只落在用户轮次开头；归档失败就不裁剪，摘要失败就标出缺口，放不下就拒绝发送。
- **记忆只记用户说过的话**：L1 事实从本轮约束 diff 里抽，画像预填和“更便宜的”推出来的预算都不算；“这次给我爸买”只在本次会话生效。
- **在 ShoppingBench 上换检索策略而不放宽约束**：它按属性逐项打分，放宽一个属性就丢分。
- **“更便宜的”是相对约束**：以用户指代的商品（没有就用上一轮首推）的详情价为锚点，收紧预算上限。
- **长期偏好按品类存**：不喜欢小米耳机，不代表不看小米手机。
- **失败不抛异常**：tool 统一返回 `{"ok", "data"/"error", "error_kind"}`；模型或循环本身出错由主循环接住，走安全回复并记录 trace。
- **空结果先问为什么空**：服务失败（重试后如实告知）和条件太严（放宽软约束）处理方式相反，不能都当成“没有商品”。
- **超时要能取消**：I/O 型 tool 用 `async def` + `asyncio.wait_for`；线程池超时只是不再等，慢下游会占满池子拖垮别的 tool。
- **约束只按 delta 改**：解析器不输出全量约束，合并规则在代码里；画像预填、“更便宜的”也走同一个 `apply_delta`，但不算用户原话。
- **同一会话串行**：一轮对话是“读 checkpoint -> 执行 -> 写回”，并发执行会丢掉一整轮，服务层按 `thread_id` 加锁。
- **评测不用被测系统的中间结果判对错**：硬约束按商品库里的真实详情价和库存判断。之前用的是 Agent 自己的证据记录，关掉证据层后评测也跟着信列表价，硬约束满足率虚高到 100%。
- **模型只负责措辞，事实由证据层决定**：接 LLM 润色回复时，回复里的每个价格都要和证据一致，对不上就退回模板。

## 已知局限与后续计划

- [ ] 用 LLM 解析器跑难例，对比规则版的提升
- [ ] 难例扩充到 50 条以上（按标签、品类拆分统计已做）
- [x] 上下文压缩：按 token 预算触发、安全切分、归档 + 增量摘要、`recall_context`
- [x] 长期记忆分层（L0–L3），事实带作用范围、确认次数和出处
- [x] 接入 ShoppingBench（adapter、官方格式 rollout、本地评分）
- [x] 回归门禁、消融表、窗口 token 统计、证据聚合并行化
- [x] 隐私与安全：记忆脱敏、套话拦截、回复事实一致性校验
- [ ] 在 ShoppingBench 上跑出 product / voucher 的第一批 ASR，按失败归因挑 2～3 类修，做消融表
- [x] 回归门禁接 CI（GitHub Actions），每个 PR 自动跑 pytest + 回归门禁（Python 3.10 / 3.12）
- [x] Skill / Tool 分层、Delta Merge、Retry / Re-plan / Clarify 决策、asyncio 并行与超时取消、HTTP API + SDK
- [x] 参考 pi：事件流 + SSE、tool 钩子、执行模式、content / data、会话树（分叉、导出轨迹）、AGENTS.md
- [x] 编排换成 pi / Claude Code 式主循环：SKILL.md 渐进加载、生命周期钩子、规则策略 / 大模型两种驱动，去掉 LangGraph
- [x] 用大模型（DeepSeek）驱动主循环跑两套用例：第一次有效结果和逐条归因见 [Bad Case 5](docs/bad_cases.md)，修复后待 k=3 重跑
- [x] 抽出通用 `agent_harness`；入口分流；第二个领域（截止日期提醒，含删除确认和主动提醒）
- [x] Plan：`todo_write` + 定期回看；一句话多品类按计划逐项推荐
- [x] 四层文件记忆（global / project / user / session），通过 context 钩子加载
- [x] skill 迭代工具（版本对比 + 抽样）、bad case 回流、门控拦截优先的错误归因
- [ ] 大模型驱动下的 skill 消融（规则策略不读 SKILL.md 正文，规则下裸工具和 skill 指标相同）
- [ ] 图谱记忆（mem0 / 图存储）；主动推荐接邮件、日历；用会话轨迹 + 评测判分做 SFT / GRPO
- [ ] 多副本部署：会话快照、会话锁、会话归属和幂等缓存放进 Redis
- [ ] 属性同义改写（“crimson” vs “red”）的核验
- [ ] 记忆加时间衰减；一次性需求改由 LLM 判断作用范围
- [ ] 用户画像和归档目前存在内存 KVStore，可以换成 Redis / Postgres
- [ ] 响应目前是模板生成，可以让 LLM 在不改动事实的前提下润色，并加“事实一致性”评测
- [ ] 检索是基于规则打分的，可以换成向量检索 + rerank

## 目录结构

```text
src/agent_harness/    通用 harness（主循环、工具网关、skill、计划、权限、记忆、分流）
src/shopping_agent/   购物领域
src/deadline_agent/   截止日期提醒领域
src/personal_agent/   组装：两个领域挂到一个入口
data/products.json    模拟商品库（39 个商品，含价格冲突、缺货、信息过期、字段缺失等情况）
eval/                 评测用例与脚本
tests/                单元测试、端到端测试、API 测试（含 ShoppingBench 离线夹具）
docs/harness.md       通用 harness：为什么共享、分层、门控、计划、四层记忆、分流
docs/iteration_story.md       迭代过程（v1 固定流程 -> 共享 harness），已做 / 计划分开
docs/design.md        设计说明
docs/context_compression.md   上下文压缩
docs/long_term_memory.md      L0–L3 长期记忆
docs/shoppingbench.md         ShoppingBench 接入与评测
docs/request_lifecycle.md     一个请求从 HTTP 入口到商品卡片的完整链路
docs/tools.md                 5 个 tool 的参数、返回值、失败方式、调用契约
docs/skills.md                6 个 skill 的使用条件和工具依赖
docs/bad_cases.md             Bad Case 复盘（trace、根因、改动、验证）
docs/architecture.md          主循环架构：钩子、skill、两种模型、代价
docs/pi_reference.md          参考 pi 和 Claude Code：借了什么、没借什么、为什么
docs/interview_followups.md   面试追问与对应的工程改进
```

## 参考

- [ShoppingBench](https://github.com/yjwjy/ShoppingBench)（Apache-2.0）：沙箱、测试任务和评测口径。本项目没有复制它的代码，只按它的接口和评分规则重新实现了客户端和本地评分。
- [TencentDB Agent Memory](https://github.com/Tencent/TencentDB-Agent-Memory)：L0–L3 分层、可追溯、BM25 + 向量 RRF 召回的思路。取舍见 [docs/long_term_memory.md](docs/long_term_memory.md)。
- [learn-claude-code](https://github.com/shareAI-lab/learn-claude-code)：“主循环不变，每次只加一个机制”的思路，TodoWrite 的定期提醒、权限、钩子、skill 加载。
- [pi](https://github.com/badlogic/pi-mono)（MIT）和 Claude Code：主循环、模型接口、生命周期钩子、Agent Skills（SKILL.md 渐进加载）、并行执行模式、content / details 分开的工具结果、事件流、工具结果清理、JSONL 会话树和分叉、AGENTS.md。只借设计，没有复制代码。借了什么、没借什么见 [docs/pi_reference.md](docs/pi_reference.md)。
