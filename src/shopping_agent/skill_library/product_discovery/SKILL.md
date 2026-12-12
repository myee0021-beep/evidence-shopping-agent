---
name: product_discovery
description: 第一层·信息获取。用户要找商品（或要“更便宜的”、换条件再找）时第一个用：把需求落成购物状态里的约束，召回候选商品。
allowed-tools: search_products
---

# 商品发现

把用户的话变成结构化条件，再召回候选 SKU。

1. 约束已经由 `update_shopping_state` 写进购物状态（这一步在加载本 skill 之前做）。没有品类就不要检索，直接问用户想买什么。
2. 调 `search_products`：品类、预算、品牌、属性都用购物状态里的值（已放宽的软约束不要再传），`purpose` 用 `candidates`。
3. 有候选：加载 `product_profiling` 拉信息。
4. 没有候选，或后面过滤完没有可推荐的：放宽一个**软约束**再检索——先去掉 `features`，再去掉 `brands_include`，最多两次；
   品类、预算、排除品牌是硬约束，不能放宽。放宽了什么要告诉用户。
5. 放宽不了：用 `purpose: nearest`（不带预算上限）找最接近的一个，照样拉信息、核验，告诉用户最接近的选项和它的实时价。
6. 工具重试后仍失败（timeout / unavailable）：是服务问题，不是没有商品。不要放宽，直接如实告诉用户。

“更便宜的”：先用 `update_shopping_state`（`source: relative`）把预算上限设成上一轮首推商品的实时价减 1，再按上面的步骤做。
