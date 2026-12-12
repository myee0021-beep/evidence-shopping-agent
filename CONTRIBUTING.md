# 开发流程

## 分支和提交

```bash
git switch main && git pull --rebase           # 主干保持最新
git switch -c feat/<一件事>                      # 一个分支只做一件事
# ……小步提交：每个 commit 能单独编译、单独说清楚
git fetch origin && git rebase origin/main      # 提 PR 前把分支挪到最新的 main 上，解决冲突
ruff check src eval tests examples && pytest -q && python eval/regression.py
git push -u origin feat/<一件事>                # 开 PR，按模板写验证结果
```

合并方式：PR 用 **squash merge** 进 main（main 上一个 PR 一个提交，回滚就是 revert 一个提交）；
分支内部更新用 **rebase**，不在功能分支里 merge main。

### merge 和 rebase 的区别（面试被问过）

| | merge | rebase |
| --- | --- | --- |
| 做法 | 生成一个合并提交，有两个父提交，把两条历史连起来 | 把我的提交一个个“摘下来”，在目标分支最新的提交上重新应用一遍，生成新的提交 ID |
| 历史 | 保留真实的分支结构，图是分叉再汇合的 | 线性，像是在最新代码上直接写的 |
| 冲突 | 一次性解决所有冲突 | 每个提交依次解决（可能解决多次） |
| 适合 | 合并公共分支、需要保留“这里合过一次”的信息 | 整理自己还没合进去的本地 / 功能分支，提 PR 前同步 main |
| 禁忌 | — | **不要 rebase 已经推送、别人也在用的分支**：提交 ID 变了，别人的历史对不上 |

`git pull --rebase` = fetch + rebase，避免在本地产生无意义的合并提交。

## 自动化检查（CI，`.github/workflows/ci.yml`）

每个 PR 和 main 上的每次推送，在 Python 3.10 / 3.12 上跑：

1. `ruff check`：未使用的导入和变量、未定义的名字、格式（AI 生成的代码最常见的问题）；
2. `pytest -q`：单测、端到端、HTTP 接口、示例脚本；
3. `python eval/regression.py`：回归门禁，任何一层指标比 `eval/baselines/` 差就失败；
4. `examples/` 里的脚本能跑通。

## AI 写的代码怎么验收

一次生成几千行的代码，不靠“再让 AI 看一遍”，靠这几步：

1. **先定接口和测试，再让 AI 填实现**：函数签名、输入输出、失败方式先写下来，测试先写（改之前应该是失败的）；
2. **按模块小步合入**：一个 PR 一件事，每次几百行以内，读得完；
3. **自己逐行读**：每个函数能讲清楚在做什么；看不懂的不合；
4. **机器检查兜底**：ruff、pytest、回归门禁、消融表都在 CI 里自动跑；
5. **看行为不只看代码**：`python -m shopping_agent.trace` 回放轨迹，`examples/model_view.py` 看模型每一步看到什么、调了什么；
6. 按 PR 模板里的“AI 生成代码的自查”逐条过。

## 改了指标

只有确认指标变化符合预期时才 `python eval/regression.py --update-baseline`，并在 PR 里写清哪些指标变了、为什么。
