# 面试追问与对应的工程改进

来源：百度地图开放平台大模型研发工程师一面。下面每一题都写清：当时的追问、这个仓库里对应的代码、能拿来讲的数字、回答思路。

**数字的来源**：除非特别说明，数字都在这个仓库的模拟商品库（39 个商品）和手写用例（基础 21 个对话 34 轮、口语难例 8 个对话 10 轮）上跑出来，命令写在每一节里，可以复现。它们说明的是“这个机制起什么作用”，不是线上效果。Shopee 项目的线上数字，只能用你当时真实测过的。

---

## Q1 改了一个策略，怎么保证整体是正向的、没引入新问题？

**代码**：[`eval/regression.py`](../eval/regression.py)、[`eval/baselines/`](../eval/baselines/)

- 固定回归集上全量重跑，和提交在仓库里的基线逐项对比；
- **分层对比**：检索召回、约束抽取、跨轮记忆、工具调用、重规划、路由、硬约束满足、端到端，任何一项下降超过阈值就判失败（退出码 1）；
- **失败阶段对比**：失败按 理解 / 检索 / 工具 / 证据 / 重规划 / 路由 自动归因，某一类失败变多就判失败，即使总数没变；
- **随机性**：LLM 解析时每个用例跑 k 次，看 pass^k，基线用同样的 k，可以设容差；
- 时延和 token 只提示、不拦截（波动大）。

**验证过它真的能拦住**：单测里把证据层关掉再跑，门禁报出 `硬约束满足率 1.0 -> 0.92`，判失败。

**踩到的坑（真实发生）**：做消融时发现，关掉证据层后硬约束满足率仍然是 100%。原因是评测在用 Agent 自己的证据记录判断“是否超预算”：证据层关了，Agent 信列表价，评测也跟着信列表价，等于让考生自己改卷。改成用商品库里的真实详情价和库存判断后，同一个版本的硬约束满足率变成 92%。

> 回答思路：每次改动都在固定回归集上全量跑，分层指标和失败阶段分布一起和基线比，任何一层退步就不合入，只看端到端会被互相抵消掉。评测本身也要防作弊：判断对错要用独立的真实数据，不能用被测系统的中间结果。我做消融时就踩过这个坑……

---

## Q2 项目最终达到什么成果？怎么证明你做的部分有效？

**代码**：[`eval/run_ablation.py`](../eval/run_ablation.py)、`build_agent(ablate=...)`

每次关掉一个模块，看它贡献了多少（`python eval/run_ablation.py`，基础用例）：

| 版本 | 硬约束满足 | 跨轮记忆 | 路由准确 | 单轮成功 | 端到端 pass@1 |
| --- | --- | --- | --- | --- | --- |
| 完整版 | 100% | 100% | 100% | 100% | 100% |
| 去掉结构化状态（每轮只看这一句话） | 100% | 53% | 85% | 85% | 81% |
| 去掉证据层（相信列表页价格和库存） | 91% | 100% | 97% | 74% | 57% |
| 去掉重规划 | 100% | 100% | 94% | 94% | 90% |
| 去掉长期记忆 | 100% | 93% | 100% | 97% | 95% |
| 去掉 skill（裸工具） | 100% | 100% | 100% | 100% | 100% |

怎么读这张表：
- **证据层**贡献最大：去掉后端到端从 100% 掉到 57%。列表价 489、详情价 529 的漫步者，缺货的索尼，都被推荐了出来；
- **结构化状态**决定多轮：去掉后跨轮记忆召回只剩 53%，“有没有更便宜的”不知道是在哪个品类、多少预算的基础上；
- **重规划**：加了按评价和性价比排序以后，首推更常是便宜的那款，“有没有更便宜的”锚点更低，更依赖放宽属性重找，所以去掉后从 95% 掉到 90%；
- **skill** 在规则策略下没有差别：规则策略不读 SKILL.md 正文，skill 的作用要用大模型驱动才测得出来（见 Bad Case 5）；
- 基础用例的满分是和规则一起写出来的，说明链路是通的，**不说明泛化能力**。口语难例上规则版端到端是 0%，见 Q5。

> 回答思路：我负责的 skill、记忆和上下文这几块，都可以用消融来证明贡献：关掉一块，看哪些指标掉了多少。线上数字用你在 Shopee 真实测过的（97% / 92% / 88%），并且准备好三件事：评测集多大、怎么构造的、“成功”怎么定义。

---

## Q3 能支持多少轮？关键信息多少轮之后不丢？资源消耗有改善吗？

**代码**：[`context.py`](../src/shopping_agent/context.py)、[`eval/run_context_eval.py`](../eval/run_context_eval.py)，详见 [context_compression.md](context_compression.md)

- 不再按轮数限制，按 token 预算压缩；约束和展示快照每轮固定注入，不参与压缩；
- 20 轮长对话（合成）：固定 5 轮在最后一轮已经丢了第 1 轮的“500 以内、不要小米”；预算压缩仍然保留；
- **资源消耗**：评测现在每轮统计发给模型的窗口 token。基础用例平均 302、最大 564 tokens；
- **如实说代价**：20 轮合成对话上，预算压缩的平均窗口是 1250 tokens，固定 5 轮是 813。它用更多 token 换约束不丢，不是又省又好。

> 回答思路：别再说“五六轮”。轮数不是上限，上限是 token 预算。关键约束不在对话历史里，在结构化状态里，所以 20 轮后也不会丢。资源上，评测每轮统计窗口 token，压缩把窗口控制在预算以内，代价是平均窗口比固定 5 轮大。

---

## Q4 用户偏好是隐私，怎么保证不互相泄露？有人套商业信息怎么办？

**代码**：[`privacy.py`](../src/shopping_agent/privacy.py)、[`archive.py`](../src/shopping_agent/archive.py)、`evidence.fact_check`

| 风险 | 做法 | 测试 |
| --- | --- | --- |
| 用户之间串数据 | 归档和记忆按 (tenant, user_id) 分命名空间；会话级记录只有同一会话能读；读不到和无权限返回同一个错误，不泄露别人的 ref 是否存在 | `test_recall_permissions` |
| 敏感信息进长期记忆 | 跨会话的原话归档前脱敏：手机号、邮箱、身份证号、银行卡号 | `test_pii_redacted_before_long_term_archive` |
| 套商业信息 / 系统提示词 / 他人信息 | 理解阶段识别（供应商、进货价、佣金、提示词、别人的订单……），入口门控直接拦下，不检索、不调任何 tool、不写记忆 | `test_guard_blocks_probing_intents` |
| 模型编造或泄露数据 | 商品详情 tool 只返回白名单字段（没有成本价、供应商）；回复里的每个价格都必须是证据层核验过的，LLM 润色后对不上就退回模板 | `test_rewriter_with_wrong_price_falls_back_to_template` |

**顺手修掉的问题**：兜底回复“最接近的是 X，Y 元”原来报的是列表价，违反了“只有详情价算数”的原则。改成先过证据层再报价，并且在事实校验里覆盖。

> 回答思路：分三层答，不要说“上游已经过滤了”：
> 1. 数据隔离：存储按用户分命名空间，读取时校验；
> 2. 输入侧：识别套话意图，直接拦截；
> 3. 输出侧：字段白名单，加上事实一致性校验。
>
> 再补一句：长期记忆写入前做脱敏，会话内的归档保留原文，但只有本会话能读。

---

## Q5 Token 怎么省？效率怎么优化？

**代码**：`llm.HybridParser`、`loop.AgentRuntime._execute`（一步里的工具调用并行）、[`eval/run_perf.py`](../eval/run_perf.py)

**规则优先、搞不定才调 LLM**：

| 用例集 | 需要调 LLM 的轮次 |
| --- | --- |
| 基础用例 | 1 / 32 |
| 口语难例 | 8 / 10 |

难例里被路由到 LLM 的，正好是规则解析错的那些：中文数字（“两千”“五百块”）、“3k”、口语否定（“别给我推小米家的”“不是苹果的”“不需要降噪”）、按品牌或位置指代（“那个华为的”“最后一个”）。命中规则的句子零延迟、零 token。LLM 的调用次数和 token 用量会写进评测的 `cost.llm_usage`。

**证据聚合并行**（`python eval/run_perf.py --latency-ms 30`，给详情服务模拟 30ms 的 RPC 时延）：

| 模式 | 端到端 p50 | 端到端 p95 | 证据聚合 p50 |
| --- | --- | --- | --- |
| 串行 | 164.9 ms | 171.4 ms | 153.4 ms |
| 并行 | 49.7 ms | 60.3 ms | 35.2 ms |

脚本会断言并行前后每一轮的路由完全一致，trace 顺序也保持稳定。下游时延是模拟值，说明的是“串行等待能省掉多少”。

其他可以讲的：上下文压缩（Q3）、超长工具结果卸载、系统指令和工具定义放在 prompt 前面以便命中 prompt cache、用 trace 数据把意图识别蒸馏到小模型。

> 回答思路：先按步骤和工具看时延和 token，再决定优化哪一段。证据聚合是串行 RPC，改成并行后时延约等于最慢的一次；意图识别用规则兜住绝大多数句子，只有口语化的句子才调大模型。

---

## Q6 你具体负责哪个 skill？

**代码**：[`tools.py`](../src/shopping_agent/tools.py)，详见 [tools.md](tools.md)（skill 和 tool 的分层见 [skills.md](skills.md)）

> 注：这个仓库后来把“skill”拆成了两层：tool 是一次下游调用（下面讲的契约都在 tool 网关里），skill 是一类任务的流程。讲 Shopee 项目时用你们团队真实的叫法。

不要只说“对比商品的 skill”，要讲契约：
- pydantic 参数校验（至少两个商品），校验失败不调下游；
- 下游超时 2s，超时会取消协程；只读 tool 超时 / 不可用时指数退避重试，业务错误（商品不存在）不重试，写操作（加购）不自动重试；
- 统一返回 `{ok, data/error, latency_ms, attempts}`，失败不抛异常，交给编排层决定重规划还是兜底；
- 价格按详情价算，结论（更便宜、评分更高）由代码计算，不让模型比大小；
- 每次调用写 trace（带 span 和 error_kind），可以按 tool 统计时延和失败率；
- 能导出 function calling schema，规则编排和 LLM 编排共用。

**tool 的下游服务**：搜索服务、商品详情服务、价格 / 促销服务、库存服务、店铺服务、评论服务、物流时效服务、用户画像、优惠券服务、风控。生产环境里这些多数是 Go / C++ 服务，Python agent 是入口层。完整对应表见 [tools.md](tools.md)。

---

## 这场还暴露的基础短板（不在仓库里，但要准备）

- **绑路（地图匹配）**：HMM + Viterbi。
  - 每个 GPS 点在一定半径内找候选路段；
  - 发射概率：点到路段的距离，按高斯分布算；
  - 转移概率：相邻两点在路网上的最短路距离，和它们的直线距离差多少；
  - 最后用 Viterbi 求整条轨迹概率最大的路段序列。
  
  要能讲清为什么不能每个点各自找最近的路：在路口、平行路、高架上下层会来回乱跳。
- **Redis 为什么快**：数据在内存里；单线程处理命令，没有锁竞争，配合 IO 多路复用（epoll）；数据结构是专门设计过的（SDS、跳表、压缩列表 / listpack、哈希渐进式 rehash）。
- **索引为什么快**：MySQL InnoDB 用 B+ 树。树很矮（三四层能放千万行），磁盘 IO 少；叶子节点连成链表，范围查询快。还要会讲聚簇索引、二级索引、回表、覆盖索引。
- **10 万 QPS 的唯一 ID**：
  - 雪花算法：时间戳 + 机房 / 机器号 + 序列号，本地生成、不依赖中心节点，要处理时钟回拨；
  - 号段模式：每个节点一次从数据库领一段号，用完再领，双 buffer 预取；
  - 多地域容灾：机房号写进 ID，各地独立生成也不会冲突。
- **Go**：百度这边主力是 C++ 和 Go。至少要能读 Go，最好把一个 tool 的下游服务用 Go 写一遍（比如商品详情服务）。

---

# 第二轮：工程型 Agent 面试的追问

来源：一场 Agent 开发岗面试的复盘。面试官在核实工程事实：有几个 tool、参数是什么、怎么接入平台、
状态怎么合并、asyncio 和 contextvars 的行为、出过什么 bad case。下面每一题都指向这个仓库里的代码和测试。

**边界**：这些是这个仓库（个人项目）的实现。Shopee 项目里的真实接口、tool 数量、接入方式，
只能讲你自己核实过的；不知道的平台模块就说“由其他团队负责，我的接入点是 ×××”，不要用这里的实现去补。

## E1 底层到底有几个 tool？参数是什么？

**代码**：[`tools.py`](../src/shopping_agent/tools.py)，参数表见 [tools.md](tools.md)（由代码生成，测试保证一致），线上 `GET /v1/tools`。

先给数字，再给参数，不要先讲 skill 怎么把模糊需求变成结构化条件：

> 9 个商品工具，按 skill 分组。Discovery 一个：search_products，按品类、预算上下限、指定 / 排除品牌、属性检索，
> category 必填，limit 默认 5、最多 20。Profiling 三个：get_product_detail、get_price、get_stock，都按 product_id，
> 详情是静态信息，价格和库存是实时的，拆开以后能在同一步里并发。Review Insight 一个：get_reviews，按 product_id，limit 默认 8。
> Filtering 两个：verify_evidence（product_id + 要复核的硬约束）、filter_by_attributes。Comparison 一个：compare_products，至少两个商品。
> Recommendation 一个：rank_products，传通过过滤的商品，可选用户在意的点。9 个都是只读的，超时 2 秒，暂时性错误重试一次。
> 另外还有 4 个会话工具：update_shopping_state、load_skill、todo_write、show_products。

## E2 你们写的 Agent 怎么接入平台？SDK 还是 HTTP？

**代码**：[`server.py`](../src/shopping_agent/server.py)、[`client.py`](../src/shopping_agent/client.py)、[`service.py`](../src/shopping_agent/service.py)，链路见 [request_lifecycle.md](request_lifecycle.md)。

只有一种接入方式：HTTP。SDK 是 HTTP 的薄封装，不是另一条路。回答时一次说清，不要在两者之间改口：

> Agent 是一个 HTTP 服务，POST /v1/chat，请求带 user_id、thread_id 和 X-Request-ID，返回路由、回复和商品卡片。
> Python SDK 只是封装了这个接口，自动沿用 thread_id，重试时复用 request_id。服务端校验会话归属，
> 同一会话加锁串行，request_id 做幂等。

## E3 写一遍 Shopping State 的 Delta Merge

**代码**：[`state_delta.py`](../src/shopping_agent/state_delta.py)，测试 `tests/test_skills_state.py`。

白板上能写出来的最小版本（完整版多了冲突处理和来源标记）：

```python
def apply_delta(prev: dict, ops: list[dict]) -> dict:
    c = {"brands_exclude": [], "brands_include": [], "features": [], **copy.deepcopy(prev)}
    for o in ops:
        op, f, v = o["op"], o.get("field"), o.get("value")
        if op == "reset":                      # 切换品类：旧约束整体作废
            c = {"brands_exclude": [], "brands_include": [], "features": []}
        elif op == "set":                      # 标量和 brands_include：覆盖
            c[f] = v
        elif op == "add":                      # brands_exclude / features：取并集
            c[f] = sorted(set(c[f]) | set(v))
        elif op == "remove":
            c[f] = [x for x in c[f] if x not in v]
    # 同一个品牌既指定又排除：这一轮动了哪边，哪边赢
    both = set(c["brands_include"]) & set(c["brands_exclude"])
    touched = {o.get("field") for o in ops}
    if both and "brands_exclude" in touched and "brands_include" not in touched:
        c["brands_include"] = [b for b in c["brands_include"] if b not in both]
    else:
        c["brands_exclude"] = sorted(set(c["brands_exclude"]) - both)
    return c
```

要能讲的点：为什么是 delta 不是全量（模型漏抄一个字段就等于删约束）；纯函数好测；三种来源只有 user 进长期记忆；
并发下两个 delta 基于同一个旧版本合并会丢更新，所以服务层按会话加锁（[Bad Case 3](bad_cases.md#bad-case-3)）。

## E4 六个 skill 的使用条件和工具依赖

**代码**：[`skills.py`](../src/shopping_agent/skills.py)，表格和取舍见 [skills.md](skills.md)。

两层：

- 信息获取与理解：Product Discovery（需求 -> 约束 -> 召回，依赖 search_products）、Product Profiling（并行拉详情 / 实时价 / 库存，
  单位归一化）、Review Insight（评论 -> 优点、高频痛点、原文出处，依赖 get_reviews）；
- 分析与决策：Product Filtering（硬约束确定性过滤，依赖 verify_evidence、filter_by_attributes）、Product Comparison
  （维度对齐，依赖 compare_products）、Product Recommendation（排序 + 理由 + 展示，依赖 rank_products、show_products）。

整体是 ReAct，skill 按需加载，不是固定流水线：找商品一般是 发现 -> 信息 -> 过滤 -> 评价 -> 推荐，过滤完没有可推荐的就回到发现放宽条件；
问某一个是 信息 -> 过滤 -> 评价；对比再加 Comparison。追问澄清不是 skill（不需要工具，模型直接问），安全拦截在入口门控。

要能说出：
- tool 是一次下游调用，skill 是一类事的 SOP + 能用的工具；skill 的工具依赖由网关强制，白名单外的调用会被拒绝；
- Filtering 为什么是 skill 又写在代码里：过滤规则是确定性的，show_products 展示前会再核验一次，模型跳过这一步也推不出违规商品；
- 过滤为什么在评价前面：只给通过过滤的商品拉评论，省调用；
- Recommendation / Comparison 不自己拉评论，读 Review Insight 记在会话状态里的结果，skill 之间靠状态传结果、不互相调用。

## E5 Retry、Re-plan、Clarify 分别在什么条件下触发？

**代码**：[`recovery.py`](../src/shopping_agent/recovery.py)，测试 `test_should_retry_policy`、`test_decide`。

| 动作 | 条件 |
| --- | --- |
| Retry | tool 返回 timeout / unavailable，tool 是只读的，次数没用完；指数退避 + 抖动 |
| Re-plan | tool 都成功了，没有可推荐的商品，还有软约束（属性、指定品牌）可放宽，次数没用完 |
| Clarify | 没有品类；指代找不到商品 |
| Fallback | 重试后服务仍失败（如实告知，不放宽）；或硬约束下确实没有商品（给最接近的） |

关键是先区分“服务失败”和“条件太严”，见 [Bad Case 1](bad_cases.md#bad-case-1)。

## E6 用 asyncio 并行调三个商品工具，带超时和重试

**代码**：`tools.acall_tool`、`tools.gather_limited`，测试 `tests/test_async_tools.py`。

白板版本：

```python
async def call_with_retry(fn, *args, timeout=2.0, retries=1, base=0.05):
    for attempt in range(retries + 1):
        try:
            return await asyncio.wait_for(fn(*args), timeout)   # 超时会取消 fn 的协程
        except (asyncio.TimeoutError, ConnectionError):
            if attempt == retries:
                raise
            await asyncio.sleep(base * 2 ** attempt * (0.5 + random.random() / 2))

async def fetch_all(ids, limit=8):
    sem = asyncio.Semaphore(limit)
    async def one(pid):
        async with sem:
            return await call_with_retry(get_detail, pid)
    return await asyncio.gather(*(one(p) for p in ids), return_exceptions=True)
```

要能讲的点：`gather` 返回顺序和输入一致；`return_exceptions=True` 让一个失败不影响其他；
信号量防止把下游打满；只有只读调用才重试；线程池 + `future.result(timeout)` 超时取消不了线程（[Bad Case 2](bad_cases.md#bad-case-2)）。

## E7 contextvars 在父子 Task 之间是什么行为？

**代码**：[`tracing.py`](../src/shopping_agent/tracing.py)，测试 `test_child_task_copies_context_at_creation`、`test_context_copy_is_shallow`、`test_tool_spans_hang_off_node_span`。

1. `create_task` / `gather` 创建 Task 时复制当前 Context，子 Task 能读到父 Task 在创建它之前设的值；
2. 子 Task 里 `set` 只改自己的副本，父 Task 和兄弟 Task 看不到；创建之后父 Task 再改，子 Task 也看不到；
3. 复制是浅拷贝，ContextVar 里放 list / dict，父子共享同一个对象，所以这里只放不可变值；
4. 线程不会自动继承：`asyncio.to_thread` 会帮你 `copy_context().run()`，自己开线程要手动做；
5. 为什么不用 `threading.local`：并行的协程在同一个线程里，区分不开。

项目里的用法：主循环每一步设置步骤名、skill、span 和 tool 白名单，当前会话也放在 contextvar 里；并行出去的 tool 调用各自生成 span，parent 都是这一步的 span。

## E8 Git、测试、代码 Review

- **merge vs rebase**：merge 保留分叉历史、生成合并提交，适合合入共享分支；rebase 把自己的提交搬到最新基线上，历史是一条线，
  只用在还没推给别人的分支上。已经推送的分支 rebase 后要 `push --force-with-lease`，会改写别人依赖的历史；
- **pytest**：这个仓库 133 个测试，fixture 临时注册 tool（`temp_tool`）、`monkeypatch` 模拟下游故障、`parametrize` 做决策表；
  CI（`.github/workflows/ci.yml`）在 Python 3.10 / 3.12 上跑 pytest 和回归门禁；
- **Review 时看什么**：失败路径（超时、空结果、并发）、有没有改写用户约束、写操作有没有被重试、trace 能不能定位问题。

## E9 讲两个能到代码层面的 bad case

见 [bad_cases.md](bad_cases.md)。每个都按“现象 -> 怎么发现 -> trace -> 根因 -> 改动 -> 怎么证明有效”讲，
并说明是代码审查时发现、写脚本复现的，不是线上事故。

## E10 参考过哪些开源项目？借了什么？

见 [pi_reference.md](pi_reference.md) 和 README 的“参考”。三个：ShoppingBench（评测环境）、TencentDB Agent Memory（分层记忆）、
pi（事件流、tool 钩子、执行模式、content / details、会话树）。要能说清每个**借了什么、没借什么、为什么没借**，
比如没借 pi “只给模型 bash”的思路，因为导购的能力在有 schema、能校验、有权限的业务 tool 里。

## E11 为什么从 LangGraph 换成 pi / Claude Code 式主循环？代价是什么？

见 [architecture.md](architecture.md)。要点：

- **执行图**：顺序写死在边上，确定、好测，但每加一类任务都要改图，模型只能在节点里填空；
- **主循环**：模型每一步决定调哪些工具，加一类任务就是加一个 SKILL.md 和几个工具；确定性的保证挪到钩子
  （PreToolUse 限制工具、补回硬约束；Stop 检查价格）和 `show_products`（重新核验）里；
- **怎么证明没改坏**：默认用规则策略驱动主循环，它产出的工具序列和原来的图一一对应，回归门禁所有分层指标、失败阶段分布完全相同；
- **代价**：跨轮携带的窗口从 302 涨到 749 tokens（系统提示 + skill 列表，固定前缀可以命中 prompt cache）；
  大模型驱动时商品发现一轮约 6 次模型调用。缓解：工具结果给模型简短的 content、同一步并行、一轮结束清理工具历史；
- **意外收获**：没有执行图框架的开销，规则策略下端到端 p50 从 17.5ms 降到 1.9ms。


---

# 第三轮：harness、skill 迭代、记忆、评测回流

对应面试笔记里的追问。完整的迭代叙事见 [iteration_story.md](iteration_story.md)，harness 设计见 [harness.md](harness.md)。

## E12 每个模块都是单独的 Agent？为什么不共享底层框架？

如实说：第一版确实是各自一套执行流程，逻辑跑通但没共享出来。后来抽成 `agent_harness`：主循环、工具网关、skill、计划、权限、
文件记忆、分流都共享，购物和截止日期提醒只写工具、SKILL.md、策略和钩子。截止日期领域不到 250 行，用来证明复用成立。
主流做法（pi、Claude Code、learn-claude-code、OpenHarness）都是这样：一个不变的循环 + 可插拔的工具 / skill / 钩子。

## E13 Agent loop 是什么？和 ReAct 什么关系？Plan 在哪？

主循环就是 ReAct：模型推理 → 调工具 → 观察结果 → 再推理，没有工具调用就结束。Plan 不是另一套引擎，而是一个工具（`todo_write`）
加一个提醒机制：连续 N 步没更新计划就往对话里插一条提醒，让模型回看计划。一句话多个需求时触发。为什么购物设 6 步不是 3 步，见 harness.md 第 6 节。

## E14 上下文是怎么加载的？

全是钩子：每一步调模型前，`context` 钩子依次返回 skill 列表、当前计划、购物状态、四层记忆，各是系统提示的一节。
加一种上下文 = 加一个钩子；消融 = 去掉一个钩子。

## E15 门控校验有哪些？

入口（套话拦截、“确认”授权）→ 工具（skill 白名单、权限 allow / confirm / deny、补回硬约束）→ 输出（价格事实校验，不过就让模型重写）→ 预算（最大步数）。
原则：不靠模型自觉的保证都写成代码门控，能单测、trace 里看得见。被门控拦下的调用在错误归因里优先。

## E16 skill 是怎么设计、怎么迭代的？

1. 按业务 SOP 拆任务类型，每类一个 SKILL.md：描述（什么时候用）、allowed-tools、步骤；
2. 离线跑评测（`eval/skill_iterate.py`），每版 skill 一行指标，抽样失败人工看；
3. 改 SKILL.md 再跑，指标不降才上线——类似不改参数的训练；
4. 失败轮次用 `harvest_badcases.py` 回流进评测集，以后守住这个问题。

要主动说的局限：规则策略不读 SKILL.md 正文，所以规则下“裸工具 vs skill”指标一样；正文写法的影响要用大模型驱动跑才看得出来，这是下一步。

## E17 记忆机制怎么做的？效果怎么证明？

四层：global（身份和通用规则）、project（领域规则）、user（长期偏好）、session（会话摘要），都是文件，前两层只读；
购物另有结构化的 L0–L3（原话 → 事实 → 偏好 → 画像），事实只从用户原话的 delta 抽，带作用范围和确认次数。
消融：去掉记忆，跨轮记忆召回 100% → 93%，pass@1 100% → 95%（`python eval/run_ablation.py`）。
图谱记忆（mem0 / 图存储）是计划，不要说做过。

## E18 评测集怎么搭的？数据怎么回流？看哪些维度？

- 用例手写，每条打能力标签；结果按标签和商品品类拆分；
- 指标分层：检索召回、硬约束满足、约束抽取、工具调用、记忆、路由、单轮成功、端到端 pass@1 / pass^k，外加分阶段时延和 token；
- 硬约束按商品库真实值判，不按 Agent 自己记的证据；
- 回流：失败轮次按（归因，失败形状）去重成候选，人工判断是 Agent 错还是期望写错，补 expect 后并入；不自动生成 expect。

## E19 网页端怎么分流到购物？主动推荐怎么做？

一个入口 `/v1/assistant/chat`：关键词打分 → 没领域词就沿用这个会话上一轮的领域（“第二个怎么样”“确认”）→ 可选分类器 → 通用回复。
主动提醒：定时任务调 `/v1/assistant/proactive`，每个领域的 `proactive()` 给出要推送的内容（比如投稿 deadline 还剩 5 天）。
邮件、日历接入和降价提醒是计划。
