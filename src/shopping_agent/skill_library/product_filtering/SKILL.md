---
name: product_filtering
description: 第二层·决策。拿到商品信息后用：按购物状态里的硬约束（品类、预算、排除品牌、有货）做确定性过滤，给出每个商品能不能推荐和证据置信度。
allowed-tools: verify_evidence, filter_by_attributes
---

# 商品筛选

过滤是确定性规则，结论以工具结果为准，不要自己判断“差不多符合”。

1. 对每个商品调用 `verify_evidence`，`constraints` 传当前约束（去掉已放宽的软约束），同一步里并行。
   - 问某一个 / 对比时 `constraints` 传空对象：只核验价格、库存、时效，不按预算排除（用户就是想了解这一个）。
2. 用户要求的属性（如“降噪”）可以先用 `filter_by_attributes` 在候选里筛；没有满足的，交给 `product_discovery` 放宽属性重找。
3. 结果：
   - 有 `usable` 的商品：加载 `review_insight` 看口碑（只看通过过滤的，省调用）；
   - 一个都没有：回到 `product_discovery` 放宽软约束重找，或找最接近的选项。
4. 即使跳过这一步，`show_products` 也会按同样的规则再核验一次，不满足硬约束的商品推不出去。
