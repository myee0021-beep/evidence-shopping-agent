---
name: product_recommendation
description: 第二层·决策。找商品流程的最后一步：在通过硬约束的商品里，结合评分、评价、性价比和用户软偏好排序，展示推荐并给出带证据的理由。
allowed-tools: rank_products, show_products
---

# 商品推荐

前置：候选已经过 `product_filtering`（只有 usable 的才能排），最好也经过了 `review_insight`。

1. 调用 `rank_products`，传通过过滤的商品 ID；`focus` 传用户在意的点（如“续航”“性价比”），不传就用购物状态里的属性要求。
2. 按排序取前 3 个调用 `show_products`。只有它展示出来的才算推荐；它会再核验一次硬约束。
3. 回复里每个商品写 1～2 条理由，用 `rank_products` 给的数据（评分、评论好评率、比预算低多少），有高频痛点要提醒。
4. 价格只用实时价。放宽过的条件、价格冲突、信息过期都要告诉用户。
5. 一句话里有多个品类：先 `todo_write` 列计划（每个品类一项），每一项从 `update_shopping_state` 切到该品类开始，
   走完发现 → 信息 → 过滤 → 评价 → 推荐，`show_products` 只展示当前品类，同一轮里多次展示会接着编号；做完一项标 `completed`。
