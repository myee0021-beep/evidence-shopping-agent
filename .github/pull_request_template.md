## 改了什么、为什么

<!-- 一两句话：解决哪个问题（链接 bad case / issue），改动的思路。 -->

## 怎么验证的

- [ ] `ruff check src eval tests examples`
- [ ] `pytest -q`（新功能 / 修 bug 先写了能复现问题的测试，改之前它是失败的）
- [ ] `python eval/regression.py`：PASS；指标有变化的写在下面，并说明原因
- [ ] 动了 skill：`python eval/skill_iterate.py --versions <旧> <新>` 对比过，抽样看过失败轮次

指标变化：

## AI 生成代码的自查（用了 AI 写代码就逐条过）

- [ ] 每个文件都读过一遍，能讲清楚每个函数在做什么；看不懂的地方已经改写或删掉
- [ ] 没有凭空出现的依赖、配置项、环境变量；新加的都在 README / config.py 里说明了
- [ ] 错误处理：失败返回 `{ok, error, error_kind}` 而不是吞掉异常；没有 `except Exception: pass`
- [ ] 并发：没有在协程里调用阻塞函数（time.sleep、同步 HTTP）；共享状态有锁或只在一个协程里改
- [ ] 边界：空列表、缺字段、单位不一致、模型返回坏 JSON 都有测试
- [ ] 改动面尽量小：一个 PR 只做一件事，和需求无关的重构单独提

## 风险和回滚

<!-- 影响哪些接口 / 指标；出问题怎么回滚（revert 这个 PR / 关掉某个开关）。 -->
