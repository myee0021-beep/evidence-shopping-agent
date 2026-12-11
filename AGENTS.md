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
pytest -q                      # 单测 + 端到端 + API
python eval/regression.py      # 回归门禁：任何一层指标比 eval/baselines/ 差就退出码 1
```

只有确认指标变化符合预期时才 `python eval/regression.py --update-baseline`，并在提交说明里写清哪些指标变了、为什么。

## 代码地图

| 想改什么 | 去哪里 |
| --- | --- |
| 加一个下游能力（tool） | `src/shopping_agent/tools.py`：参数模型 + `@tool(...)`；写操作设 `idempotent=False`，有先后依赖设 `execution_mode="sequential"`；然后 `python -m shopping_agent.tools` 重新生成 `docs/tools.md` 的参数表 |
| 加一类任务（skill） | 新建 `src/shopping_agent/skill_library/<name>/SKILL.md`（name、description、allowed-tools、操作说明）；在 `skills.py` 的 `_RULES` 里加规则策略的匹配条件和优先级；在 `tests/test_skills_state.py::test_select_skill` 加用例；更新 `docs/skills.md` |
| 改约束合并规则 | `src/shopping_agent/state_delta.py`，只改 `apply_delta`，它必须保持纯函数 |
| 改重试 / 重规划 / 追问的判断 | `src/shopping_agent/recovery.py` 的 `should_retry` 和 `decide` |
| 在 tool 调用前后插逻辑（权限、审计、脱敏） | 写一个 PreToolUse / PostToolUse 钩子，传给 `build_agent(hooks=ToolHooks(before=[...], after=[...]))`，不要改网关；用户输入和结束前的检查用 `AgentHooks(user_prompt_submit=[...], stop=[...])` |
| 主循环 | `src/shopping_agent/loop.py`；下一步做什么由模型决定（规则策略在 `model.py`），循环本身只负责执行、钩子和收尾。下游调用统一走工具 + `acall_tool` |
| HTTP 接口 | `service.py`（逻辑）、`server.py`（路由）、`client.py`（SDK） |

## 约定

- 文档和注释用中文；新功能要在 `docs/` 里写清设计和取舍，数字要能用仓库里的命令复现；
- 价格只认证据层的详情价，回复里出现的价格必须通过 `fact_check`；
- 硬约束（品类、预算、排除品牌）不能自动放宽；
- tool 失败不抛异常，返回 `{ok, error, error_kind}`，由 `recovery.decide` 处理；
- 改了 bug 要先写一个能复现它的测试，复盘写进 `docs/bad_cases.md`；
- 商品数据是模拟的，不要加任何真实平台的链接或数据。
