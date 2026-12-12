# 面试复盘：电商 Agent 项目暴露的问题和补法

三场面试（一场 agent 平台方向、中控技术、阿里）里关于电商 Agent 项目的追问，逐条对应到：**当时哪里没答好 → 仓库里补了什么 → 推荐的回答**。
只覆盖电商 Agent，其他经历不在这里。

> 边界：这个仓库是个人项目，按自己的理解重新实现。讲 Shopee 时，数字、团队、接口只说你核实过的；讲设计和代码细节时，可以用这个仓库举例，并说明是自己复现的版本。

## 0. 先统一口径（三场里前后矛盾的地方）

面试官会拿前后对不上的话追问，这几条**每次都要说一样的**：

| 问题 | 面试里说过的 | 统一成 | 仓库依据 |
| --- | --- | --- | --- |
| 有几个 skill | 一场说 6 个两层，阿里那场说“差不多 12 个” | **6 个，两层各 3 个** | `src/shopping_agent/skill_library/`、[skills.md](skills.md) |
| 底层有几个 tool | 没给出数字 | **9 个商品工具 + 4 个会话工具** | [tools.md](tools.md)、`GET /v1/tools` |
| 框架参考谁 | 一场说参考 pi agent 自研，阿里说参考 LangGraph 自研 | **参考 Claude Code 和 pi 自研的 ReAct 主循环**，不要再提 LangGraph；被问到 LangGraph 就讲两者的区别（Q10） | [architecture.md](architecture.md)、[pi_reference.md](pi_reference.md) |
| 是 ReAct 还是 Plan-and-Execute 还是 workflow | 中控那场先说“基于 skill 的 workflow”，又说“Plan and Execute”，最后说“也可以理解成 ReAct” | **核心是 ReAct**；一句话里有多个需求才触发 Plan（todo_write + 每几步不更新就提醒回看）；第一版是固定 workflow | [harness.md](harness.md) 第 3、6 节 |
| 意图识别 | 说成“固定流程”“二分类” | 大模型驱动时**没有单独的意图分类步骤**：模型第一步看 skill 列表自己决定加载哪个；规则策略用 `select_task` 模拟这一步 | `skills.select_task`、`model.RulePolicy._start` |
| 长期记忆什么时候写 | 先说“不会每句话写”，又说“定时写入吧” | 会话状态每一步实时写；用户明确说“记住”实时写；其他长期记忆**回复返回后异步写**（不是定时任务）；预算这类偏好确认 2 次才进画像 | [long_term_memory.md](long_term_memory.md) “写入时机”一节 |

## 1. 逐条复盘

### Q1 产品形态是什么？为什么个人助理里要单独做一个购物 Agent？（平台方向那场）

**没答好**：说成“一个模块”“引流”，面试官没听懂为什么要单独做。

**推荐回答**：
> 产品是一个个人助理，网页和 App 一个对话入口，下面按场景分流，电商是其中一个场景。单独做购物 Agent 不是另起一套框架：
> 所有场景**共享同一个 harness**（主循环、工具网关、skill 加载、门控、记忆、trace），每个场景只提供自己的工具、skill 和钩子。
> 购物单独成模块，是因为它有一组别的场景没有的东西：商品工具、价格和库存的证据校验、硬约束不能放宽、跳转商品链接。

**仓库里**：`src/agent_harness/`（共享）、`src/shopping_agent/` 和 `src/deadline_agent/`（两个场景）、`agent_harness/router.py`（入口分流）。见 [harness.md](harness.md) 第 1、8 节。

### Q2 第一版 workflow 里，“3000 以内的冰箱”是怎么检索的？召回还是过滤？（平台方向那场）

**没答好**：把按品类、预算筛商品说成“召回”，面试官指出这根本不需要向量检索。

**推荐回答**：
> 品类、预算、品牌、有货这些是**结构化条件，直接当过滤条件**，不走语义检索。检索工具 `search_products` 的参数就是品类（必填）、预算上下限、指定 / 排除品牌、属性、规格范围，
> 先按这些过滤，再按评分、属性命中、销量排序取前 5 个。只有“适合跑步的耳机”这种说不成字段的需求，才需要文本 / 向量召回补充。
> 另外，检索用的是列表价，只做粗筛；真正判断超不超预算，要用 `get_price` 的实时价在过滤这一步复核。

**仓库里**：`retrieval.py`（过滤 + 排序）、`tools.SearchArgs`、`evidence.hard_violations`。

### Q3 skill 叫什么、各有哪些工具、schema 放在哪？（平台方向那场、阿里）

**没答好**：说 schema 写在 skill 里，面试官纠正“skill 只告诉模型怎么做，schema 应该在 tool / MCP 里”；被问 product discovery 有几个工具时答不出来。

**推荐回答**：
> 三样东西分开放：
> - **tool**：一次原子调用。参数 schema 用 pydantic 定义在代码里，自动导出成 function calling 的 JSON Schema 给模型；**校验在网关里由代码做**，不合法直接返回 `invalid_args`，不调下游；
> - **skill**：一个 SKILL.md，只有三样：description（什么时候用）、allowed-tools（能调哪些工具）、正文 SOP（按什么步骤做、遇到什么情况怎么办）。它不定义 schema；
> - **会话状态**：结构化的购物约束，模型只输出这句话的变化（delta），代码按固定规则合并。
>
> 6 个 skill：Discovery（search_products）、Profiling（get_product_detail / get_price / get_stock）、Review Insight（get_reviews）、
> Filtering（verify_evidence / filter_by_attributes）、Comparison（compare_products）、Recommendation（rank_products / show_products）。

**仓库里**：[skills.md](skills.md)、[tools.md](tools.md)（参数表由代码生成，测试保证一致）、`agent_harness/tools.py` 的 `acall_tool`。

### Q4 工具怎么设计？哪些是原子 API 封装、哪些是业务组合？要是有 500 个工具呢？（中控）

**没答好**：只说了“有商品搜索、商品详情”。

**推荐回答**：
> 工具分三类：原子能力（搜索、详情、实时价格、库存、评论，各对应一个下游服务，只读、可重试）；
> 确定性的业务计算（核验硬约束、对比、排序，纯代码，不让模型自己算）；会话工具（改约束、加载 skill、写计划、展示）。
> 价格和库存从详情里拆出来，是因为它们是实时数据、详情是静态的，拆开后能在同一步里并发、也能分别缓存。
>
> 工具多了以后有两个问题：schema 本身就是大头 token，选项太多模型容易选错。做法是**工具也渐进披露**：
> 每一步只把核心工具 + 当前 skill 声明的工具的 schema 给模型，skill 列表负责告诉模型“有哪些能力”，加载了 skill 才看到具体工具。
> 500 个工具就按业务域分组进 skill，模型面对的永远是几个 skill 描述 + 十个以内的工具。

**仓库里**：`agent_harness/loop.py` 的 `visible_tools`（`tool_exposure="skill"`，默认开）；测试 `test_model_only_sees_tools_of_the_loaded_skill`。

### Q5 模型怎么告诉系统“我要加载这个 skill”？什么时候加载？（中控）

**没答好**：答成了检索和向量索引，最后才说到“结构化的 tool call”。

**推荐回答**：
> 加载 skill 本身就是一个工具：`load_skill(name)`。系统提示里只放 6 个 skill 的名字和一句话描述；模型想用哪个，就在回复里返回一个 function call：
> `{"name": "load_skill", "arguments": {"name": "product_profiling"}}`。主循环执行它，把 SKILL.md 正文作为工具结果放回对话，
> 同时把可用工具切换成这个 skill 声明的那些；下一步模型就看得到、也调得了这些工具。没加载就调，会被 PreToolUse 门控拒绝，并把原因回给模型。
> 加载时机由模型自己定，一轮里可以按需加载多个（找商品一般依次加载 5 个），不是开头一次性全加载。

**仓库里**：`python examples/model_view.py` 会把一轮里模型每一步**看到的工具**和**发出的 tool call** 原样打印出来，面试前跑一遍。

### Q6 记忆、门控的控制层在哪？是模型自己决定注入，还是代码在某一步一定会做？（中控）

**推荐回答**：
> 都在代码里，不靠模型：
> - **上下文加载是钩子**：每一步调模型前，`context` 钩子依次拼上 skill 列表、当前计划、购物状态、四层记忆，代码决定注入什么；模型唯一能主动做的是调 `recall_context` 取回被压缩掉的原文；
> - **门控有四道**：入口（套话拦截、“确认”授权）→ 工具调用前（skill 白名单、权限、补回漏传的硬约束）→ 输出（回复里的价格必须核验过，不过就打回重写）→ 预算（最多 20 步）。

**仓库里**：`agent_harness/loop.py` 文件开头的钩子表，[harness.md](harness.md) 第 4、5 节。

### Q7 什么时候追问、什么时候 replan？两个分支谁决定？（中控）

**推荐回答**（`recovery.decide`，纯代码）：

| 情况 | 动作 |
| --- | --- |
| 没有品类；“第二个”指不到商品 | 追问（不调商品工具，直接问） |
| 工具重试后仍失败（超时、服务不可用） | 如实告诉用户服务不可用，**不放宽条件**（Bad Case 1） |
| 工具都成功，但没有满足硬约束的商品，还有软约束可放宽 | replan：回到 Discovery，先放宽属性，再放宽指定品牌，最多两次 |
| 放宽不了 | 找忽略预算后最接近的一个，按实时价报价 |

### Q8 场景题：“我家整体厨房，冰箱预留了宽 70 深 65 的位置，有推荐吗？”会调哪些 skill？（阿里）

**没答好**：答成“商品发现 + 商品对比”，漏了尺寸怎么判断；而且当时仓库也确实不支持尺寸约束。

**仓库里补了**：数值规格硬约束（尺寸、重量、续航、电池……）。解析成 `specs: {"宽度": {"max": 70, "unit": "cm"}}`，和预算一样是硬约束、不会被放宽；
单位先归一化（mm / cm、g / kg、分钟 / 小时）再比较；**商品缺这项数据时标成“无法确认”，不当成符合**，回复里单独告诉用户。

**推荐回答**：
> 1. 先写状态：品类冰箱、尺寸上限（宽 70cm、深 65cm）。没说预算就先不问，尺寸更关键；连尺寸都没给才追问；
> 2. Discovery：按品类和尺寸范围检索候选（尺寸超出的直接过滤掉，缺尺寸数据的先留着）；
> 3. Profiling：并发拉详情、实时价、库存，规格单位归一化（“700mm”和“70cm”是一回事）；
> 4. Filtering：用归一化后的尺寸做确定性比较，超出的排除，缺数据的标“无法确认”，不推荐但要说出来；
> 5. Review Insight：给通过的拉评论，看噪音、制冷这些用户在意的点；
> 6. Recommendation：排序，卡片上把宽、深亮出来让用户自己核对，有高频痛点就提醒。
>
> 对比不是这个问题的主路径，用户说“这两款哪个好”时才用 Comparison。

**仓库里**：`profiling.spec_violations`、`understanding.parse_specs`、评测用例 `c22_spec_weight`、`c23_spec_battery`（商品库里没有冰箱，用跑鞋重量、耳机续航验证同一套机制）。

### Q9 多个 skill 谁来协同？（阿里）

**推荐回答**：
> 模型决定下一步用哪个 skill，harness 负责执行和兜底：执行工具（同一步的调用并发）、门控、把每个 skill 的结果记进会话状态。
> skill 之间不互相调用，靠会话状态传结果：比如 Recommendation 排序用的评价数据，是 Review Insight 记在状态里的，没跑过评价分析就不算评价分。

### Q10 和 LangGraph 有什么不一样？（阿里）

**没答好**：只说“参考它，按业务定制”。

**推荐回答**：
> LangGraph 是**图**：节点和边写死执行顺序，状态按 reducer 合并，checkpointer 存每一步。好处是确定、好测；问题是每加一类任务就要改图，模型只能在节点里填空。
> 我们第一版是固定的 workflow（lookup、compare 这类写死的流程），多轮场景一多就改不动了，问题和图编排一样。现在是参考 Claude Code 和 pi 的**一个不变的 ReAct 循环**：模型每一步决定调什么，加一类任务 = 加一个 SKILL.md 和几个工具；
> 确定性不靠边，靠钩子和门控（白名单、补回硬约束、展示前再核验、价格事实校验）。代价是每一轮模型调用次数多了（找商品约 8 次），所以工具结果给模型的是简短文本、同一步并发、一轮结束清理工具历史。
> 换架构时用规则策略驱动新循环，回归门禁所有指标和换之前一样，证明没改坏。

### Q11 长期画像是实时写还是异步抽取？（平台方向那场）

见上面“统一口径”和 [long_term_memory.md](long_term_memory.md)。要点：**会话状态实时；明确“记住”实时；其他长期记忆回复后异步写；画像要确认 2 次；读的时候按规则聚合，每个字段能追溯到原话**。
仓库里 `memory_write=deferred` 时，服务层在回复返回后执行 `flush_memory`（测试 `test_service_flushes_memory_after_responding`）。

### Q12 交付物是什么？agent 怎么接入平台？（平台方向那场）

**没答好**：在“harness SDK”“额外写的接口”之间来回改口，还被指出“特别喜欢加‘吧’，是不是不确定”。

**推荐回答**（一次说完，不改口）：
> 两层交付：harness 是一个 Python 包（主循环、工具网关、skill、门控、记忆），各场景在它上面写自己的 Agent；
> 每个 Agent 以 HTTP 服务的形式接入平台（`POST /v1/chat`，SSE 流式版本 `/v1/chat/stream`），平台按场景把请求转过来。
> 服务层负责会话归属校验、同一会话加锁串行、request_id 幂等。Python SDK 只是 HTTP 的薄封装。

**仓库里**：`service.py`、`server.py`、`client.py`，[request_lifecycle.md](request_lifecycle.md)。

### Q13 怎么保证 agent 的质量？（平台方向那场）

**推荐回答**：
> 分层评测：检索召回、约束抽取、工具调用、跨轮记忆、路由、硬约束满足（按商品库真实值判，不用 Agent 自己的记录）、端到端 pass@1 / pass^k，结果按能力标签和品类拆开；
> 每次改动过回归门禁，任何一层掉了 CI 失败；每个模块做消融证明贡献；失败轮次按归因去重回流进评测集，人工补期望；
> 换大模型驱动时先看 loop_errors 再看指标——第一次真实大模型评测，8 类失败里只有 1 类是模型能力问题（Bad Case 4、5）。

### Q14 协程和线程的区别？父子协程之间的 contextvars？（平台方向那场）

**仓库里**：`python examples/async_basics.py`，每个结论都写成了 assert。要点：
- 线程由操作系统抢占式调度，CPython 有 GIL，适合 I/O 不适合 CPU 密集；协程在一个线程的事件循环里，只在 `await` 处让出，切换便宜；协程里调阻塞函数会卡住整个循环；
- `create_task` / `gather` 创建 Task 时**复制当时的 Context**：子 Task 读得到父的值；子 Task 里 set 只改自己的副本；父在创建之后再 set，子看不到；
- 新线程默认是空 Context，要 `copy_context().run()` 手动带过去（`tracing.run_sync`）；
- `asyncio.wait_for` 超时会真正取消协程，线程池 + `future.result(timeout)` 做不到（Bad Case 2）。

### Q15 AI 一次写 2000 行代码怎么验证？有人 review 吗？有自动化工具吗？merge 和 rebase 有什么区别？（平台方向那场）

**没答好**：“用 AI 再查一遍”“领导不 review”“没有自动化工具”，rebase 说不清。

**仓库里补了**：CI 里加了 ruff（未使用的导入 / 变量、未定义的名字）、示例脚本检查；PR 模板里有“AI 生成代码自查”清单；[CONTRIBUTING.md](../CONTRIBUTING.md) 写了分支、rebase、squash merge 的流程和 merge / rebase 对比。

**推荐回答**：
> 先定接口和测试再让 AI 填实现；按模块小步合入，每个 PR 几百行以内、自己逐行读；CI 里跑 lint、单测、回归门禁；最后用 trace 回放看行为。
> merge 生成一个合并提交、保留分叉历史；rebase 把我的提交在目标分支最新提交上重放一遍、历史是线性的、提交 ID 会变，所以只 rebase 自己还没共享的分支。我们提 PR 前 rebase 到最新 main，合进 main 用 squash。

### Q16 做过工程化项目吗？比如 Web 后端（平台方向那场）

**推荐回答**：这个仓库的 HTTP 服务就是：FastAPI，`/v1/chat` 和 SSE 流式接口，会话归属校验、同一会话 `asyncio.Lock` 串行（Bad Case 3：并发请求丢了一整轮）、`X-Request-ID` 幂等和链路追踪、会话分叉、Python SDK 带重试。

### Q17 “还有什么你觉得做得好的？”——答了“没有”（阿里）

**不要说“没有”**。准备两个能讲到代码的亮点，二选一：
1. **服务挂了被当成“没有商品”**（Bad Case 1）：空结果先问为什么空，服务失败和条件太严处理方式相反；
2. **第一次真实大模型评测，一半失败不是模型的问题**（Bad Case 5）：评测提示词泄露、路由判定依赖规则策略的字段、Stop 反馈被模型讲给用户……逐条写测试修掉；
3. （新）**规格缺数据 ≠ 不符合**：缺尺寸的商品标“无法确认”，不推荐但要说出来。
4. （新）**重构 skill 后效果反而变差，靠版本对比发现并修掉**（Bad Case 6）：说明 skill 设计要用大模型在固定用例上和上一版比，规则测不出来。

## 2. 表达上的问题

- **先给结论和数字，再展开**：“6 个，两层各 3 个”“9 个商品工具”，而不是先讲背景；
- **少用“吧”“可能”“差不多”**：不确定就说“这块不是我负责的，我知道的是……”，确定的就直接说；
- **分清“我”和“我们”**：我负责的是 skill 体系、记忆和状态管理、harness 执行控制，每块准备一个能讲到代码的例子；
- **被追问细节时别跳到别的概念**：问“模型怎么加载 skill”，答 tool call，不要讲到向量检索；
- 面试前跑一遍 `python examples/model_view.py` 和 `python examples/async_basics.py`，把输出当讲稿。
