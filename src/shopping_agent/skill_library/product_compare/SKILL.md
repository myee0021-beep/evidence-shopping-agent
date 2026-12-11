---
name: product_compare
description: 用户要对比上一轮展示过的两个或更多商品时使用（“第一个和第三个对比一下”）。
allowed-tools: get_product_detail, verify_evidence, compare_products
---

# 商品对比

1. 按展示快照把“第一个”“第三个”解析成商品 ID。指代不到就改用 `clarify_need`。
2. 对这些商品调用 `get_product_detail` 和 `verify_evidence`（`constraints` 传空对象，对比不受预算限制），可以并行。
3. 调用 `compare_products`。“更便宜”“评分更高”用它算出的结论，不要自己比大小。
4. 有商品拿不到详情：说明是商品不存在还是服务暂时不可用，不要拿半份数据做对比。
