---
name: product_detail
description: 用户追问上一轮展示过的某一个商品时使用（“第二个怎么样”）。
allowed-tools: get_product_detail, verify_evidence
---

# 单品追问

1. 按展示快照把序号解析成商品 ID。指代不到就改用 `clarify_need`。
2. 调用 `get_product_detail` 和 `verify_evidence`（`constraints` 传空对象）。
3. 回复价格（详情价）、库存、评分、销量、商家和商家评分、特性、链接。
4. 证据里的问题要说出来：价格冲突、信息过期、缺少商家评分。
