# AGENTS.md

给在这个仓库里工作的编程 Agent（和人）看的说明。

## 环境

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"        # 加 [api] 才能起 HTTP 服务，加 [llm] 才能用大模型（解析或驱动主循环）
```

Python ≥ 3.10。CI 在 3.10 和 3.12 上跑。

## 改完必须跑

```bash
ruff check src eval tests examples   # 未使用的导入 / 变量、未定义的名字
pytest -q                      # 单测 + 端到端 + API
python eval/regression.py      # 回归门禁：任何一层指标比 eval/baselines/ 差就退出码 1
```

分支、rebase、PR 和 AI 生成代码的自查清单见 `CONTRIBUTING.md` 和 `.github/pull_request_template.md`。

只有确认指标变化符合预期时才 `python eval/regression.py --update-baseline`，并在提交说明里写清哪些指标变了、为什么。

## 代码地图

三层：`src/agent_harness/`（通用，不 import 任何领域代码）→ `src/shopping_agent/`、`src/deadline_agent/`（领域模块）→ `src/personal_agent/`（组装 + 分流）。设计见 `docs/harness.md`。

| 想改什么 | 去哪里 |
| --- | --- |
| 主循环、钩子、门控、预算 | `src/agent_harness/loop.py`（所有领域共用，改了要跑全部测试） |
| 工具网关（校验、超时、重试、并行、trace） | `src/agent_harness/tools.py` |
| 计划 / 权限 / 文件记忆 / 分流 | `agent_harness/todo.py`、`permissions.py`、`memory_files.py`、`router.py` |
| 加一个新领域 | 照 `src/deadline_agent/agent.py`：`ToolRegistry` 注册工具、写 `skill_library/<name>/SKILL.md`、写模型（规则策略或 `OpenAIModel`）、继承 `Agent`；在 `personal_agent/__init__.py` 加一条 `Route`；`pyproject.toml` 的 package-data 加上 SKILL.md |
| 改 skill 并验证 | 复制到 `eval/skill_versions/<新版>/` 改，`python eval/skill_iterate.py --versions <旧> <新>` 对比、看抽样失败，再覆盖回去 |
| 失败轮次回流进评测集 | `python eval/harvest_badcases.py eval/results/<用例>/failed_traces.jsonl`，人工补 expect、标 accept，再 `--accept` |
| 加一个下游能力（tool） | `src/shopping_agent/tools.py`：参数模型 + `@tool(...)`；写操作设 `idempotent=False`，有先后依赖设 `execution_mode="sequential"`；然后 `python -m shopping_agent.tools` 重新生成 `docs/tools.md` 的参数表 |
| 加一个 skill | 新建 `src/shopping_agent/skill_library/<name>/SKILL.md`（name、description、allowed-tools、SOP）；在 `skills.py` 的 `LAYERS` 加一行（层、中文名）；规则策略在 `model.py` 里决定什么时候加载它；在 `tests/test_skills_state.py` 加用例；更新 `docs/skills.md` |
| 改商品数据（评论、规格） | 改 `data/gen_reviews_specs.py` 再运行，结果写进 `data/products.json`；评论分析和单位归一化在 `src/shopping_agent/profiling.py` |
| 改约束合并规则 | `src/shopping_agent/state_delta.py`，只改 `apply_delta`，它必须保持纯函数 |
| 改重试 / 重规划 / 追问的判断 | `src/shopping_agent/recovery.py` 的 `should_retry` 和 `decide` |
| 在 tool 调用前后插逻辑（权限、审计、脱敏） | 写一个 PreToolUse / PostToolUse 钩子，传给 `build_agent(hooks=ToolHooks(before=[...], after=[...]))`，不要改网关；用户输入和结束前的检查用 `AgentHooks(user_prompt_submit=[...], stop=[...])` |
| 购物领域的钩子和收尾 | `src/shopping_agent/loop.py`（`AgentRuntime` 继承 harness 的 `Agent`）；下一步做什么由模型决定（规则策略在 `model.py`） |
| HTTP 接口 | `service.py`（逻辑）、`server.py`（路由，含 `/v1/assistant/*` 分流入口）、`client.py`（SDK） |

## 约定

- 文档和注释用中文；新功能要在 `docs/` 里写清设计和取舍，数字要能用仓库里的命令复现；
- 价格只认证据层的详情价，回复里出现的价格必须通过 `fact_check`；
- 硬约束（品类、预算、排除品牌、规格范围）不能自动放宽；规格缺数据算“无法确认”，不算符合；
- tool 失败不抛异常，返回 `{ok, error, error_kind}`，由 `recovery.decide` 处理；
- 改了 bug 要先写一个能复现它的测试，复盘写进 `docs/bad_cases.md`；
- 商品数据是模拟的，不要加任何真实平台的链接或数据。
