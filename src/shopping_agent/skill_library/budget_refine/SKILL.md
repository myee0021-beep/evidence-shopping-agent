---
name: budget_refine
description: 用户说“有没有更便宜的”这类相对条件、且上一轮展示过商品时使用。以指代商品的价格为锚点收紧预算再找。
allowed-tools: search_products, get_product_detail, verify_evidence, show_products
---

# 相对约束（更便宜的）

1. 锚点：用户指代的商品（“第二个更便宜的”），没有指代就用上一轮展示的第一个。价格取展示快照里的核验价。
2. 调用 `update_shopping_state`，`source` 设为 `relative`，把 `budget_max` 设为 min(原预算上限, 锚点价 - 1)。
   这是推出来的约束，不是用户原话，不会进长期记忆。
3. 之后的流程和 `product_discovery` 一样：检索、并行拉详情、核验、`show_products`。
4. 回复开头说明“在「锚点商品」（价格）的基础上找更便宜的”。
