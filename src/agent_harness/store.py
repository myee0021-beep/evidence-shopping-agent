"""存储：长期记忆用的键值存储 + 会话状态存储。不依赖任何 Agent 框架。

1. KVStore：按 (namespace, key) 存 dict，namespace 是字符串元组，search 按前缀查。
   长期记忆（L0 归档、L1 事实、L3 画像）都存在这里。生产环境换成 Redis / Postgres，接口不变。

2. SessionStore：按 thread_id 存会话状态，每一轮结束存一份快照（参考 pi / Claude Code 把会话存成追加写的记录）。
   - latest(thread_id)：续聊用；
   - at_turn(thread_id, n)：分叉（fork）用，取第 n 轮结束时的状态；
   快照是深拷贝，后面的轮次不会改到前面的快照。
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Item:
    namespace: tuple[str, ...]
    key: str
    value: dict[str, Any]
    updated_at: float = field(default_factory=time.time)


class KVStore:
    def __init__(self) -> None:
        self._data: dict[tuple[str, ...], dict[str, Item]] = {}

    def put(self, namespace: tuple[str, ...], key: str, value: dict[str, Any]) -> None:
        self._data.setdefault(tuple(namespace), {})[key] = Item(tuple(namespace), key, copy.deepcopy(value))

    def get(self, namespace: tuple[str, ...], key: str) -> Item | None:
        return self._data.get(tuple(namespace), {}).get(key)

    def delete(self, namespace: tuple[str, ...], key: str) -> None:
        self._data.get(tuple(namespace), {}).pop(key, None)

    def search(self, namespace_prefix: tuple[str, ...], limit: int = 10) -> list[Item]:
        prefix = tuple(namespace_prefix)
        out = [it for ns, items in self._data.items() if ns[: len(prefix)] == prefix for it in items.values()]
        return out[:limit]


class SessionStore:
    def __init__(self) -> None:
        self._snapshots: dict[str, list[dict[str, Any]]] = {}

    def latest(self, thread_id: str) -> dict[str, Any] | None:
        snaps = self._snapshots.get(thread_id)
        return copy.deepcopy(snaps[-1]) if snaps else None

    def save(self, thread_id: str, state: dict[str, Any]) -> None:
        self._snapshots.setdefault(thread_id, []).append(copy.deepcopy(state))

    def at_turn(self, thread_id: str, turn: int) -> dict[str, Any] | None:
        for s in reversed(self._snapshots.get(thread_id, [])):
            if s.get("turn") == turn:
                return copy.deepcopy(s)
        return None

    def history(self, thread_id: str) -> list[dict[str, Any]]:
        return copy.deepcopy(self._snapshots.get(thread_id, []))
