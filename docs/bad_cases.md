# Bad Case 复盘

每个 case 都按同一个结构写：现象 -> 怎么发现的 -> trace 里看到什么 -> 根因 -> 改了哪里 -> 怎么证明有效。
修复前的输出是在改动前的代码（commit `40791e7`）上用脚本实际跑出来的。

这三个都是在这个仓库里做代码审查时发现、再写脚本复现的，不是线上事故。面试时如实这么说。

> **架构说明**：这三个 case 发生在 LangGraph 执行图版本上，下面的“修复前”输出和节点名（`judge`、`gather_evidence`）都是当时的。
> 之后编排换成了 pi / Claude Code 式主循环（[architecture.md](architecture.md)），修复还在，只是位置变了：
>
> | case | 执行图版本的修复位置 | 主循环版本的修复位置 |
> | --- | --- | --- |
> | 1 服务故障被当成没有商品 | `retrieve` / `gather_evidence` 写 `tool_errors`，`judge` 调 `recovery.decide()` | PostToolUse 记录钩子写 `tool_errors`；规则策略调 `recovery.decide()`；`render.classify_outcome` 判定 `service_unavailable` |
> | 2 超时线程占满线程池 | 工具网关改 asyncio | 不变（工具网关）；并行从节点内部挪到主循环的一步里 |
> | 3 同一会话并发丢一整轮 | 服务层按 thread_id 加锁（防 checkpoint 覆盖） | 不变（服务层）；防的是会话快照被覆盖 |
>
> 回归测试（`test_bad_case_1_search_outage_is_not_a_replan`、`test_timeouts_do_not_exhaust_capacity`、
> `test_concurrent_requests_on_one_thread_are_serialized`）在主循环版本上同样通过。

---

<a id="bad-case-1"></a>
## Bad Case 1：搜索服务挂了，Agent 却告诉用户“没有符合条件的商品”

**现象**：搜索服务不可用时，用户问“500 以内的降噪耳机”，Agent 先放宽了“降噪”这个要求再搜一次，
最后回复“在你的条件下没有找到可以放心推荐的商品”。

**怎么发现的**：读 `judge` 的代码时注意到，它只看“有没有可用候选”，不看候选为什么是空的。
于是把 `search_products` 换成一个总是抛 `ConnectionError` 的函数，跑一轮。

**修复前的 trace**：

```text
route: fallback | relaxed: ['features'] | replan_count: 1
response: （没有同时满足属性要求的商品，先放宽属性要求）
在你的条件下没有找到可以放心推荐的商品。
  [t1]   └─ skill search_products({... "features": ["降噪"], ...}) -> FAIL ConnectionError: search service unavailable 0.48ms
  [t1] retrieve             0.5ms {"candidates": []}
  [t1] judge               0.01ms {"route": "replan", "reason": "no_usable_candidate"}
  [t1] replan              0.01ms {"relaxed": "features"}
  [t1]   └─ skill search_products({...不带 features...}) -> FAIL ConnectionError: search service unavailable 0.25ms
  [t1] judge                0.0ms {"route": "fallback", "reason": "no_usable_candidate"}
```

**根因**：“服务失败”和“条件太严”在状态里长得一样，都是 `candidates == []`。judge 把服务失败当成了条件太严：
- 对用户说了错误的信息（不是没有商品，是没查到）；
- 放宽了用户的约束，而放宽本来是给“真的没有商品”准备的；
- 重规划变成了一次变相的重试，而且每重规划一次，约束就松一点。

**改动**：
- `retrieve` / `gather_evidence` 把重试后仍失败的 tool 写进 `state.tool_errors`（带 `error_kind`）；
- 决策抽到 `recovery.decide()`：先看本轮有没有服务类失败（`timeout` / `unavailable` / `internal`），
  有就直接兜底，原因是 `service_unavailable`，不放宽约束；没有失败、结果确实为空，才重规划；
- 回复改成如实说明服务暂时不可用；
- 重试只在 tool 网关里做（只读 tool、暂时性错误、指数退避），编排层不再“靠重规划重试”。

**修复后的 trace**：

```text
  [t1]   └─ tool search_products({... "features": ["降噪"], ...}) -> FAIL[unavailable] ConnectionError: search service unavailable 19.53ms x2
  [t1] retrieve            19.6ms {"candidates": []}
  [t1] gather_evidence     0.18ms {"usable": [], "rejected": {}, "tool_errors": [{"tool": "search_products", "kind": "unavailable"}]}
  [t1] judge               0.06ms {"route": "fallback", "decision": "fallback", "reason": "service_unavailable"}
回复：商品服务暂时不可用（已自动重试），这次没能拿到可靠的商品信息。你的条件我已经记下了，稍后再问我一次就好。
```

**怎么证明有效**：
- `tests/test_skills_state.py::test_bad_case_1_search_outage_is_not_a_replan`：搜索服务持续失败时，
  `relaxed == []`、`replan_count == 0`、回复里没有“没有找到”，网关内重试了 2 次；
- `test_detail_outage_is_not_a_replan`：详情服务全部超时，同样不放宽；
- `test_genuine_empty_result_still_replans`：真的没有商品时（300 以内没有降噪耳机）仍然会放宽“降噪”；
- 回归门禁两套用例 PASS，分层指标没有变化。

> 面试怎么讲：“空结果”有两种原因，服务失败和条件太严，处理方式完全相反。前者要重试、如实告知，
> 后者才放宽软约束。我把 tool 的失败类型带进状态，judge 先判断是不是服务问题，再决定重规划。

---

<a id="bad-case-2"></a>
## Bad Case 2：超时的线程不会被取消，线程池被占满后，连 1ms 的 tool 都超时

**现象**：详情服务变慢（3 秒才返回）、超时设 50ms 时，连续 32 次详情调用都超时；
之后调用一个本身不到 1ms 的 `search_products`，也报超时。

**怎么发现的**：原来的超时是 `ThreadPoolExecutor.submit(fn).result(timeout=...)`。
`future.result(timeout)` 只是“不再等”，并不会停止线程。于是写脚本压了 32 次慢调用（线程池大小是 32）。

**修复前的输出**：

```text
32 次详情调用都超时，耗时 1.63s；线程池里仍在跑的线程： 32
随后调用一个本身只要 <1ms 的 search_products： {'ok': False, 'error': 'timeout after 50ms', 'latency_ms': 50.36, 'attempts': 1}
```

**根因**：Python 线程不能从外部强行终止。超时后线程继续占着池子里的位置，等下游慢慢返回。
下游一慢，池子很快被占满，后面所有 tool（包括健康的）都在排队，排队时间超过超时时间就全部超时。
一个下游的问题扩散成了整个 Agent 不可用。另外，32 次调用要 1.63 秒，是因为每批只能跑 32 个、还要排队。

**改动**：tool 网关改成 asyncio：
- I/O 型 tool 写成 `async def`，超时用 `asyncio.wait_for`，超时会向协程抛 `CancelledError`，真正停下来；
- 纯计算的 tool（微秒级）直接调用，不开线程；
- 只有同步阻塞 SDK 才用 `asyncio.to_thread`（`blocking=True`），并在文档里写明这种情况超时取消不了；
- 证据聚合用 `asyncio.gather` + 信号量并行，替代线程池。

**修复后的输出**：

```text
32 次详情调用：32 次超时，耗时 0.05s
活着的线程数: 1
随后 search_products: {'ok': True, 'data': ['E09', 'E05', 'E03', 'E10', 'E01'], 'latency_ms': 0.15, 'attempts': 1}
```

**怎么证明有效**：
- `tests/test_async_tools.py::test_timeouts_do_not_exhaust_capacity`：32 次超时在 1 秒内结束，之后健康的 tool 正常返回；
- `test_timeout_cancels_coroutine`：超时后协程收到了 `CancelledError`；
- `test_parallel_evidence_same_decisions_as_serial`：并行和串行的路由、展示商品、tool 调用顺序完全一致；
- 并行收益没有变：模拟 30ms 详情时延时，端到端 p50 串行 165ms、并行 44ms（线程池版本是 49.7ms）。
  这次改动的收益不是更快，是**超时能取消、慢下游不会拖垮别的 tool**。

> 面试怎么讲：线程池加 future 超时只是调用方不等了，线程还在跑，下游一慢就把池子占满，
> 故障会扩散。改成 asyncio 后超时会取消协程；真的只能用同步 SDK 的，就单独放线程里，并且接受它取消不了。

---

<a id="bad-case-3"></a>
## Bad Case 3：同一个会话的两个请求同时到达，有一轮整个丢了

**现象**：同一个 `thread_id` 上，“500 以内”和“不要小米”两个请求并发执行。
两个请求都返回第 2 轮，最终状态里只有其中一个的约束，另一轮（包括它的消息记录）丢了。

**怎么发现的**：做 HTTP 服务时考虑到前端可能重复提交、用户可能连发两句，写了并发脚本。

**复现输出**（直接并发调执行图，不经过服务层的锁）：

```text
turns returned: 1 1 | final turn: 1 | final constraints: {..., 'category': '蓝牙耳机', 'budget_max': 500}
user messages kept: ['500以内的蓝牙耳机']      # “不要小米”这一轮整个没了
```

**根因**：一轮对话 = 读 checkpoint -> 跑完所有节点 -> 写回 checkpoint。两个请求同时读到同一个版本，
各自合并完再写回，后写的覆盖先写的，经典的丢失更新。delta 合并本身是对的，问题出在两次合并的基础是同一个旧版本。

**改动**：`service.ShoppingAgent` 按 `thread_id` 加 `asyncio.Lock`，同一会话的请求排队执行，不同会话之间不受影响；
同时用 `(thread_id, request_id)` 做幂等，客户端重试不会把同一轮执行两次。
单进程用内存锁就够；多副本部署时要换成分布式锁（比如 Redis `SET NX PX`），或者按 `thread_id` 做一致性哈希路由到同一个副本。

**怎么证明有效**：
- `tests/test_api.py::test_concurrent_requests_on_one_thread_are_serialized`：两个并发请求得到第 2、3 轮，
  最终约束同时有 `budget_max=500` 和 `brands_exclude=["小米"]`；
- 把锁临时换成空实现再跑，两个请求都是第 2 轮、`budget_max` 丢失，说明这个测试确实能抓到问题；
- `test_same_request_id_is_executed_once`：同一个 `X-Request-ID` 发两次，返回同样的结果，轮次不增加。

---

## 顺手修掉的小问题：trace 回放里出现 `ERROR None`

`compact_context` 的 trace 里有一个键叫 `status`（压缩状态：noop / compacted），合并进节点事件时覆盖了节点自己的
`status: ok`，回放显示成 `ERROR None`。改成 `compact_status`，并加了测试：正常一轮里所有节点的 `status` 都是 `ok`。

## 更早的一个：评测在用被测系统的中间结果判对错

见 [interview_followups.md 的 Q1](interview_followups.md#q1-改了一个策略怎么保证整体是正向的没引入新问题)：
关掉证据层后硬约束满足率仍然是 100%，因为评测在用 Agent 自己的证据记录判断是否超预算。改成用商品库里的真实详情价后是 92%。

---

<a id="bad-case-4"></a>
## Bad Case 4：第一次用大模型（DeepSeek）驱动主循环，评测几乎全挂，但没有一个是模型的错

**现象**：`python eval/run_eval.py --model llm --k 3` 在常规用例上端到端 5%，口语难例 0%，所有失败都被归成“路由错误”。

**怎么发现的**：评测会把失败轮次的完整 trace 写进 `eval/results/<用例集>/failed_traces.jsonl`。逐条看 `type=turn` 记录的 `error`，
90 次失败全是同一个异常，主循环连第一步都没走完。之后又连续暴露了三个问题，一个接一个修：

| 顺序 | 报错 / 现象 | 根因 | 改动 | 回归测试 |
| --- | --- | --- | --- | --- |
| 0 | 异常被算成“路由错误” | 归因先看评测失败项（`route=...`），没先看这一轮是不是已经崩了 | 主循环出错的轮次归为 `exception@loop`；trace 记录报错堆栈最内层 8 帧；评测输出 `loop_errors` | `trace.attribute` 的单测 |
| 1 | `TypeError: process() takes no keyword arguments`，每轮都报 | 服务端用 brotli 压缩响应；openai 3.x 底层的 httpx2 按新版 brotli 的接口解压，用户环境（conda base）是旧版 brotli 1.1.0 | 请求头只声明 `gzip, deflate`，不让服务端用 brotli | `test_openai_model_does_not_ask_for_brotli`（在装了 brotli 1.1.0 的环境里也跑过） |
| 2 | `RuntimeError: Event loop is closed`，时好时坏（57 次失败里 42 次） | 同步入口每轮 `asyncio.run` 开一个新循环、跑完就关；大模型客户端跨轮复用，连接池里的连接属于上一个已关闭的循环 | 客户端按事件循环创建，循环变了就新建 | `test_llm_client_survives_sync_invoke_across_turns`（本地真实 HTTP 服务 + keep-alive） |
| 3 | 剩下的 15 次失败全是“推荐 -> 兜底”：模型反复检索 3～5 次后说没有商品 | 模型把品类写成“耳机”，商品库里叫“蓝牙耳机”，检索永远为空。规则解析器有同义词表，大模型不知道合法品类有哪些 | 系统提示列出合法品类；`update_shopping_state` 和 `search_products` 把同义词规范成标准品类；不认识的品类返回 `not_found` 并附上可选值 | `test_model_category_synonym_is_normalized`、`test_unknown_category_is_an_error_the_model_can_fix` |

每个回归测试都先在修复前的代码上确认会失败。

**经验**：
- 规则策略驱动时这四个问题一个都暴露不出来：规则不联网、不复用客户端、同义词表在解析器里。**换驱动方式，等于换了一批失败路径**，要真跑一遍；
- 评测要能区分“模型答错”和“系统出错”，否则会对模型下错误结论；
- 给模型用的工具，参数取值要么写进 schema / 系统提示，要么在工具里规范化，**认不出来就报错并给出可选值**，不能静默返回空。

## Bad Case 5：第一次有效的大模型评测——一半的失败是评测和 harness 的问题

**背景**：修完 Bad Case 4 后，DeepSeek（deepseek-chat）驱动主循环，`python eval/skill_iterate.py --model llm`，k=1。

| 用例集 | 版本 | 工具调用 | 路由准确 | 单轮成功 | pass@1 |
| --- | --- | --- | --- | --- | --- |
| cases（21 个对话，34 轮） | 裸工具 | 0% | 85% | 76% | 67% |
| cases | skill | 75% | 88% | 79% | 71% |
| cases_hard（8 个对话，10 轮） | 裸工具 | — | 80% | 70% | 62% |
| cases_hard | skill | — | 80% | 80% | 75% |

硬约束满足率两个版本都是 100%，端到端 p50 约 6 秒一轮。

**逐条看失败轨迹，按“谁的错”分类：**

| 现象 | 谁的错 | 原因 | 改动 |
| --- | --- | --- | --- |
| 裸工具“工具调用正确率 0%” | 评测 | 消融去掉了 `load_skill`，系统提示里却还写着“用 load_skill 加载 skill”，模型每轮都去调一个不存在的工具，记为工具失败 | 裸工具版本用不提 skill 的系统提示 |
| “第二个怎么样”“最后一个怎么样”答得对，却记成 fallback（4 轮） | harness | 路由判定靠规则策略填的 `focus`；大模型自己做指代消解，直接对商品 ID 拉详情，不填 `focus` | 判定时按“本轮拉过详情、且上一轮展示过”的商品推出 focus |
| “这两个哪个好”（展示了 3 个）、“那个华为的”（展示了两款华为）模型选择追问 | 评测期望 | 这两句话本来就有歧义，追问是合理的 | 人工复核后，期望改为“对比 / 追问都算对”（用例里记了 `review_notes`） |
| 一句话两个品类，只推荐了耳机 | 流程 + skill | `show_products` 只展示当前品类，键盘全被过滤，但工具只返回了展示出来的卡片，模型不知道键盘被拒了；skill 里也没写多品类怎么做 | 工具结果里写出未展示的商品和原因、提示先切品类；`product_discovery` 加“多品类”步骤（todo_write -> 每项切品类 -> 检索 -> 展示） |
| “换个话题，看看跑鞋”后还排除小米 | 状态规则 | 规则策略会发 reset，大模型只 set 了品类 | 写进代码：换品类时，上一品类的预算、品牌、属性（这句话没提到的）自动清掉 |
| “还是看看索尼的吧”只去掉了排除，没加指定 | 理解 | 工具描述没讲这种说法 | 工具描述补一句 |
| 裸工具回复里出现“抱歉，上一条回复里有两处价格没有经过核验” | harness | Stop 门控的反馈被模型当成要对用户说的话 | 反馈写明“内部检查，用户看不到，直接给出改正后的回复，不要道歉” |
| 跑完打出 `RuntimeError: Event loop is closed` | harness | 每轮一个事件循环，旧客户端在循环关掉后才被回收 | 同步入口每轮结束前，在同一个循环里关掉客户端 |

**结论**：

- 修之前，“skill 比裸工具好 4～13 个百分点”这句话不能说：样本只有 21 + 8 个对话、k=1，差别是 1～2 个用例；
  而且裸工具的分数被评测问题压低了。有意义的差别是**定性**的：裸工具在“那个华为的”“最后一个”这类追问里会重新检索、调 `show_products`
  （变成又推荐一遍），skill 版本的 `product_detail` 不允许调 `show_products`，就不会；
- 8 类问题里，模型能力问题只有 1 类（“还是看看索尼的”）；其余是评测、harness、skill 写法；
- 每条都先写了测试（`tests/test_loop.py` 末尾 4 个），再改代码；规则策略的回归门禁不变。

**下一步**：重跑 `skill_iterate.py --model llm --k 3`，看修完之后两个版本的差别和稳定性（pass^3）。

## Bad Case 6：第二版 skill 上大模型后，比第一版差

**背景**：skill 从“按任务拆”（第一版，提交 `6118d4a`）改成“按能力分两层”（第二版）后，用 `bash eval/compare_versions.sh 1`
在同一批用例上跑 DeepSeek，每个用例 1 次：

| 用例集 | 版本 | 有无 skill | 工具调用 | 路由准确 | 单轮成功 | pass@1 |
| --- | --- | --- | --- | --- | --- | --- |
| 基础（21 个对话，34 轮） | 第一版 | 无 | 75% | 97% | 94% | 95% |
| | 第一版 | 有 | 100% | 100% | 100% | 100% |
| | 第二版 | 无 | 100% | 94% | 85% | 81% |
| | 第二版 | 有 | 75% | 94% | 91% | 90% |
| 口语难例（8 个对话，10 轮） | 第一版 | 无 / 有 | — | 100% | 100% | 100% |
| | 第二版 | 无 | — | 90% | 80% | 75% |
| | 第二版 | 有 | — | 90% | 80% | 75% |

硬约束满足率全部 100%。第二版有 skill 时端到端 p50 约 13 秒，裸工具约 10 秒。

规则策略下两版指标完全一样，所以只有换成大模型才看得出来——这正是做版本对比的原因。

**逐条看第二版的失败轨迹（有 skill 的 5 轮）：**

| 现象 | 原因 | 改动 |
| --- | --- | --- |
| “耳机不要索尼”“别给我推小米家的耳机”：模型反问预算和偏好，没有推荐（2 轮） | 第二版系统提示里的 SOP 参考写了“信息不够就直接问”，没说清什么算“不够”；模型把“没说预算”当成了信息不够 | SOP 参考写明：知道品类就直接找，只说了排除品牌、没说预算也一样；只有不知道品类或指代对不上才问 |
| 一句话两个品类：第二个品类没推荐出来，计划没做完；接着“第四个怎么样”也错（连锁） | ① 每加载一个 skill，大模型要多花一次模型调用；两个品类 × 5 个 skill，20 步用完了。② 白名单只认**最后加载的** skill：在 product_recommendation 下回去检索键盘，`search_products` 被拒 | 白名单改成“这一轮加载过的所有 skill 的工具之和”；SOP 参考提示可以在同一步连续加载几个 skill；步数上限 20 -> 30 |
| “耳机，不需要降噪”：模型把“不需要降噪”写进了 features | 工具描述没讲否定说法 | `update_shopping_state` 的描述补上：否定的属性不写进 features |

裸工具版本另外两类问题（“更便宜的”把预算设成等于锚点价、“最后一个怎么样”又调了 show_products），也补进了工具描述和 SOP 参考。

**结论**：

- 第二版的能力拆分本身没问题（规则策略下指标不变，工具调用都在白名单里），问题出在**大模型怎么用它**：提示写法、白名单粒度、步数预算。
  这些都是只有真实模型跑过才会暴露的；
- 每条都先写了测试（`test_skills_loaded_earlier_in_the_turn_stay_usable` 等），规则策略的回归门禁不变；
- 样本小（k=1），第一版 100% 不代表第一版就没有问题，但第二版的失败原因都是系统性的、能复现的，不是随机波动。

**下一步**：重跑 `bash eval/compare_versions.sh 1`（必要时 `3`），确认第二版至少追平第一版，再比步数和时延。
