"""会话日志：追加写的 JSONL，每条记录有 id 和 parent_id，组成一棵树（参考 pi 的 session 文件格式）。

和会话状态存储（store.SessionStore）的分工：
- SessionStore 存“当前状态”，给主循环续聊和分叉用，会被上下文压缩改写；
- 会话日志存“发生过什么”，只追加、不修改：每轮的原话、回复、skill、路由、约束 delta、调用过的 tool。
  用来回放、审计、分叉，也可以导出成轨迹数据（参考 pi 把会话公开成数据集来改进模型）。

记录类型：

| type | 字段 | 什么时候写 |
| --- | --- | --- |
| session | thread_id, user_id, forked_from | 新会话第一轮之前；分叉时 parent_id 指向被分叉的那一轮 |
| turn | turn, request_id, user, assistant, skill, route, deltas, constraints, products, tool_calls | 每轮结束 |

分叉（fork）不复制历史记录，新会话的 session 记录的 parent_id 指向原会话里的那一轮，
沿着 parent_id 往上走就能还原完整路径（`path()`）。

配置了目录（环境变量 SESSION_DIR）就同时写到 `<目录>/<thread_id>.jsonl`。
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any, Iterable


class SessionLog:
    def __init__(self, directory: str | Path | None = None):
        self.directory = Path(directory) if directory else None
        if self.directory:
            self.directory.mkdir(parents=True, exist_ok=True)
        self._by_thread: dict[str, list[dict[str, Any]]] = {}
        self._by_id: dict[str, dict[str, Any]] = {}

    def has(self, thread_id: str) -> bool:
        return thread_id in self._by_thread

    def append(self, thread_id: str, entry: dict[str, Any], parent_id: str | None = None) -> dict[str, Any]:
        entries = self._by_thread.setdefault(thread_id, [])
        if parent_id is None and entries:
            parent_id = entries[-1]["id"]
        rec = {"id": uuid.uuid4().hex[:8], "parent_id": parent_id, "thread_id": thread_id, "ts": round(time.time(), 3), **entry}
        entries.append(rec)
        self._by_id[rec["id"]] = rec
        if self.directory:
            with open(self.directory / f"{thread_id}.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        return rec

    def entries(self, thread_id: str) -> list[dict[str, Any]]:
        return list(self._by_thread.get(thread_id, []))

    def find_turn(self, thread_id: str, turn: int) -> dict[str, Any] | None:
        return next((e for e in self._by_thread.get(thread_id, []) if e["type"] == "turn" and e["turn"] == turn), None)

    def path(self, thread_id: str) -> list[dict[str, Any]]:
        """从根到这个会话最新一条记录的完整路径，跨过分叉点。"""
        entries = self._by_thread.get(thread_id)
        if not entries:
            return []
        out, cur = [], entries[-1]
        while cur is not None:
            out.append(cur)
            cur = self._by_id.get(cur["parent_id"]) if cur["parent_id"] else None
        return out[::-1]

    def threads(self) -> list[str]:
        return list(self._by_thread)


def turn_entry(out: dict[str, Any], request_id: str, query: str) -> dict[str, Any]:
    """从一轮执行的最终状态里抽出要记录的内容。"""
    turn = out.get("turn", 0)
    events = [e for e in out.get("trace", []) if e.get("turn") == turn]
    summary = next((e for e in events if e["type"] == "turn"), {})
    route = out.get("route")
    return {
        "type": "turn",
        "turn": turn,
        "request_id": request_id,
        "user": query,
        "assistant": out.get("response", ""),
        "skill": out.get("skill"),
        "skills": out.get("skills_used", []),
        "route": route,
        "deltas": summary.get("deltas", []),
        "constraints": out.get("constraints", {}),
        "products": out.get("shown", []) if route in ("recommend", "caveat") else out.get("focus", []),
        "tool_calls": [
            {"tool": e["tool"], "args": e["args"], "ok": e["ok"], "error_kind": e.get("error_kind"), "attempts": e.get("attempts")}
            for e in events
            if e["type"] == "tool"
        ],
    }


def to_trajectories(log: SessionLog, thread_ids: Iterable[str] | None = None) -> list[dict[str, Any]]:
    """每个会话导出一条轨迹：按路径排好的每一轮（原话、tool 调用、回复、路由）。"""
    out = []
    for tid in thread_ids or log.threads():
        turns = [e for e in log.path(tid) if e["type"] == "turn"]
        if turns:
            out.append(
                {
                    "thread_id": tid,
                    "turns": [{k: e.get(k) for k in ("user", "skill", "skills", "tool_calls", "assistant", "route")} for e in turns],
                }
            )
    return out


def load_dir(directory: str | Path) -> SessionLog:
    """从磁盘上的 JSONL 文件重建日志（导出时用）。"""
    log = SessionLog()
    for f in sorted(Path(directory).glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                log._by_thread.setdefault(rec["thread_id"], []).append(rec)
                log._by_id[rec["id"]] = rec
    return log


if __name__ == "__main__":
    import sys

    # python -m shopping_agent.sessions <SESSION_DIR>  -> 每行一条轨迹（JSONL）
    for traj in to_trajectories(load_dir(sys.argv[1])):
        print(json.dumps(traj, ensure_ascii=False))
