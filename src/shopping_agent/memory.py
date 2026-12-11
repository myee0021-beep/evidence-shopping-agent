"""记忆入口。

1. 会话记忆（短期）：store.SessionStore，按 thread_id 保存每一轮结束时的会话状态，续聊和分叉都从这里读。
   会话内的上下文压缩见 context.py。
2. 长期记忆：store.KVStore，按 user_id 跨会话保存。内部分 L0–L3 四层（见 agent_memory/），
   最上层的 L3 画像写在 PROFILE_NS 下，新会话第一次出现某个品类时读出来预填约束。

两层的区别：会话状态管“这次对话进行到哪了”，长期记忆管“这个用户是什么样的人”。
"""

from __future__ import annotations

from typing import Any

from .store import KVStore

PROFILE_NS = ("profiles",)


def load_profile(store: KVStore, user_id: str) -> dict[str, Any]:
    item = store.get(PROFILE_NS, user_id)
    return dict(item.value) if item else {}
