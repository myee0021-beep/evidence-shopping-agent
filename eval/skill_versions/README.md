# skill 版本（给 skill_iterate.py 对比用）

| 目录 | 说明 |
| --- | --- |
| `v0_no_verify/` | 演示用的旧版：`product_filtering` 的 `allowed-tools` 漏了 `verify_evidence`。用来演示“skill 白名单是代码强制的，漏声明一个工具，指标直接掉，错误归因会指到 `skill_or_permission@verify_evidence`”。不是真实的历史版本。 |
| 当前版 | `src/shopping_agent/skill_library/` |

新写一版 skill：复制当前版到这里改，跑 `python eval/skill_iterate.py --versions <旧> <新>`，指标不降、抽样看过没问题，再覆盖回 `src/shopping_agent/skill_library/`。
