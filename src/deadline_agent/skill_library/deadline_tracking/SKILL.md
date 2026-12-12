---
name: deadline_tracking
description: 用户要记录、查看或删除截止日期（论文投稿、作业、报名等）时使用；到期前会主动提醒。
allowed-tools: add_deadline, list_deadlines, remove_deadline
---

# 截止日期管理

1. 记录：从用户的话里抽出事项名称和日期，调用 `add_deadline`。日期统一成 YYYY-MM-DD；
   只说了“1 月 30 号”时，取今天之后最近的那一天。没说日期就先问日期，不要猜。
2. 查看：调用 `list_deadlines`，默认看未来 30 天；按日期排序回复，标出还剩几天。
3. 删除：调用 `remove_deadline`。删除需要用户确认：第一次调用会被拦下，
   先告诉用户要删哪一项并请他回复“确认”，用户确认后再调用一次。
4. 回复里的日期只能来自工具结果，不要自己推算星期几之类没有核对过的信息。
