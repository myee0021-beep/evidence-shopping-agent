"""Trace 回放与错误归因。

主循环的每一步（type=step）、每次工具调用（type=tool）、钩子拦截（type=hook）和每轮结论（type=turn）都会留在会话的 trace 里。
- replay()：按轮次把决策轨迹打印出来，复盘 bad case；
- attribute()：根据轨迹判断一轮对话错在哪个阶段（理解 / 检索 / 证据 / 决策）。

命令行用法：
    python -m shopping_agent.trace eval/results/cases_hard/failed_traces.jsonl
"""

from __future__ import annotations

import json
import sys
from typing import Any


def turn_events(trace: list[dict[str, Any]], turn: int) -> list[dict[str, Any]]:
    return [e for e in trace if e.get("turn") == turn]


def replay(trace: list[dict[str, Any]], turn: int | None = None) -> str:
    """按顺序打印：主循环每一步（模型决定调哪些工具）、每次工具调用、钩子拦截、这一轮的结论。"""
    lines = []
    for e in trace:
        if turn is not None and e.get("turn") != turn:
            continue
        t = e["type"]
        if t in ("tool", "skill"):  # "skill" 是 bench adapter 的旧格式
            name = e.get("tool") or e.get("skill")
            mark = "ok" if e["ok"] else f"FAIL[{e.get('error_kind', '?')}] {e['error']}"
            retry = f" x{e['attempts']}" if e.get("attempts", 1) > 1 else ""
            lines.append(f"  [t{e['turn']}]   └─ {name}({_short(e['args'])}) -> {mark} {e['latency_ms']}ms{retry}")
        elif t == "step":
            what = "、".join(e["tool_calls"]) if e["tool_calls"] else "最终回复"
            skill = f" [{e['skill']}]" if e.get("skill") else ""
            lines.append(f"  [t{e['turn']}] step {e['step']:<2}{skill} -> {what}  ({e['latency_ms']}ms)")
        elif t == "hook":
            lines.append(f"  [t{e['turn']}] hook {e['hook']} 拦截：{_short(e.get('blocked'))}")
        elif t == "turn":
            keys = ("skill", "route", "fallback_reason", "relaxed", "usable", "rejected", "tool_errors", "decision", "fact_check")
            summary = {k: e.get(k) for k in keys if e.get(k) not in (None, [], {})}
            status = "" if e.get("status") == "ok" else f" ERROR {e.get('error')}"
            lines.append(f"  [t{e['turn']}] = turn {e['latency_ms']}ms{status} {_short(summary, 400)}")
    return "\n".join(lines)


FAILURE_STAGE = (
    ("constraints.", "understanding"),
    ("memory.", "understanding"),
    ("recall=", "retrieval"),
    ("tools=", "tool_call"),
    ("relaxed=", "replan"),
    ("违反硬约束", "evidence"),
    ("不应被推荐", "evidence"),
    ("route=", "routing"),
)


def attribute(trace: list[dict[str, Any]], turn: int, failures: list[str] | None = None) -> str:
    """错误归因：先看评测失败项指向哪个阶段，再看轨迹里第一个“看起来不对”的地方。"""
    # 模型或循环本身出错时，后面的“路由不对”“约束不对”都是它的结果，归到异常
    if any(e["type"] == "turn" and e.get("status") == "error" for e in turn_events(trace, turn)):
        return "exception@loop"
    # 被门控拦下的工具调用（skill 没声明、权限拒绝）：路由 / 证据不对只是它的后果。
    # 迭代 skill 时最常见：新版 SKILL.md 的 allowed-tools 漏了一个工具，不这样归因会被误判成“路由错误”。
    blocked = [e for e in turn_events(trace, turn) if e["type"] == "tool" and e.get("error_kind") == "forbidden"]
    if blocked:
        return "skill_or_permission@" + blocked[0]["tool"]
    for f in failures or []:
        for prefix, stage in FAILURE_STAGE:
            if f.startswith(prefix) or prefix in f:
                return stage
    events = turn_events(trace, turn)
    summary = next((e for e in events if e["type"] == "turn"), {})
    if summary.get("status") == "error":
        return "exception@loop"
    if any(e["type"] in ("tool", "skill") and not e["ok"] for e in events):
        return "tool_failure"
    if not any(e["type"] == "tool" and e["tool"] not in ("update_shopping_state", "load_skill", "todo_write") for e in events):
        return "understanding"  # 一个商品工具都没调：模型（或规则）判断信息不够、直接追问了
    searched = any(e["type"] == "tool" and e["tool"] == "search_products" for e in events)
    if searched and not summary.get("candidates"):
        return "retrieval"
    if searched and not summary.get("usable"):
        return "evidence"
    return "decision_or_generation"


def _short(obj: Any, limit: int = 160) -> str:
    s = json.dumps(obj, ensure_ascii=False, default=str)
    return s if len(s) <= limit else s[: limit - 3] + "..."


if __name__ == "__main__":
    path = sys.argv[1]
    with open(path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            print(f"== {rec['case_id']} turn {rec['turn']} | 归因：{rec['attribution']} | 失败项：{rec['failures']}")
            print(replay(rec["trace"], rec["turn"]))
            print()
