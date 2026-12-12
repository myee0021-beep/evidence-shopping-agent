"""权限门控：哪些工具可以直接用、哪些要用户确认、哪些禁止。

    allow    直接执行（默认）
    confirm  第一次调用被拦下，模型要先向用户说明并请他确认；用户回复“确认 / 好的 / 是的”后，下一次同样的调用放行一次
    deny     一律拒绝

写操作、不可逆的操作（删数据、下单、发邮件）设成 confirm。确认状态跨轮保存在会话状态里，用一次就失效。
"""

from __future__ import annotations

import re
from typing import Any

from .tools import ToolCall, current_session

CONFIRM_RE = re.compile(r"^\s*(确认|确定|好的?|是的?|可以|行|ok|yes|y)\s*[。.!！]?\s*$", re.I)


def permission_hook(policy: dict[str, str]):
    """PreToolUse 门控。policy: {工具名: allow | confirm | deny}。"""

    def hook(call: ToolCall) -> str | None:
        mode = policy.get(call.name, "allow")
        if mode == "deny":
            return f"tool {call.name} is denied by permission policy"
        if mode != "confirm":
            return None
        s = current_session()
        if s is None:
            return None
        granted = s.setdefault("confirmed_tools", [])
        if call.name in granted:
            granted.remove(call.name)  # 用一次就失效
            s.pop("pending_confirmation", None)
            return None
        s["pending_confirmation"] = {"tool": call.name, "args": call.args}
        return f"tool {call.name} 需要用户确认：先告诉用户要做什么（{call.args}），请他回复“确认”后再调用"

    return hook


def confirmation_hook(state: dict[str, Any], prompt: str) -> None:
    """UserPromptSubmit：上一轮有待确认的操作、这一轮用户说“确认”，就放行那个工具一次。"""
    pend = state.get("pending_confirmation")
    if pend and CONFIRM_RE.match(prompt):
        state.setdefault("confirmed_tools", []).append(pend["tool"])
    return None
