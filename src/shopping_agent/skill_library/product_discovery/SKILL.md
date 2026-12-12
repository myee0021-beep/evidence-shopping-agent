---
name: product_discovery
description: 用户要找商品、且已知品类时使用。按约束检索候选，核验证据后推荐；没有结果时放宽软约束重新检索。
allowed-tools: search_products, get_product_detail, verify_evidence, show_products
---

# 商品发现

1. 用 `search_products` 检索候选，参数用购物状态里的约束（品类、预算、品牌、属性），`purpose` 用 `candidates`。
2. 对每个候选调用 `get_product_detail`，可以在同一步里并行发起。
3. 对拿到详情的候选调用 `verify_evidence`，`constraints` 传当前约束（去掉已放宽的软约束），同样可以并行。
4. 根据结果决定下一步：
   - 有 `usable` 的商品：按检索顺序取最多 3 个，调用 `show_products`。只有它展示的商品才算推荐。
   - 本轮有工具重试后仍失败（timeout / unavailable / internal）：不要放宽约束，直接告诉用户服务暂时不可用。
   - 工具都成功、但没有可推荐的商品：放宽一个软约束重新检索。先去掉 `features`，再去掉 `brands_include`，最多两次。
     品类、预算、排除品牌是硬约束，不能放宽。
   - 放宽不了：用 `purpose: nearest` 检索（不带预算上限），对价格最低的那个拉详情、核验，告诉用户最接近的选项和价格。
5. 回复里的价格只能用核验过的详情价。放宽了什么要告诉用户。

## 一句话里有多个品类

比如“500 以内的降噪耳机，再来一把 300 以内的机械键盘”：

1. 先用 `todo_write` 列计划，每个品类一项，第一项标 `in_progress`；
2. 对每一项：`update_shopping_state` 切到这个品类和它自己的约束（预算不要串到别的品类）-> 检索 -> 详情 -> 核验 -> `show_products`；
   `show_products` 只展示**当前**品类的商品，所以必须先切品类再展示；同一轮里多次展示会接着编号；
3. 每做完一项就用 `todo_write` 标成 `completed`，再开始下一项；
4. 最后的回复按品类分组，序号和展示的编号一致。
