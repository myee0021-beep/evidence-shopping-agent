"""Plan = 待办清单（参考 Claude Code 的 TodoWrite、learn-claude-code s03）。

- 复杂请求（多个子任务）先用 todo_write 列出计划，再逐项执行，每做完一项更新状态；
- 同一时间只能有一项 in_progress：逼着模型一项一项做，不跳着做；
- 提醒（nag）：还有没做完的项、而模型连续 N 步没更新待办时，主循环往下一次工具结果里塞一条 <reminder>。
  模型干着干着会忘了计划，这个简单的提醒就能把注意力拉回来。

ReAct 是主循环本身（想 -> 调工具 -> 看结果 -> 再想）；Plan 不是另一套执行引擎，只是循环里的一个工具 + 一个钩子。
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from .tools import Tool, ToolRegistry, require_session

Status = Literal["pending", "in_progress", "completed"]
MARK = {"pending": "[ ]", "in_progress": "[>]", "completed": "[x]"}


class TodoItem(BaseModel):
    content: str = Field(min_length=1, max_length=200)
    status: Status = "pending"


class TodoArgs(BaseModel):
    items: list[TodoItem] = Field(min_length=1, max_length=20, description="完整的待办清单（每次传全量，覆盖旧的）")

    @model_validator(mode="after")
    def one_in_progress(self) -> "TodoArgs":
        if sum(i.status == "in_progress" for i in self.items) > 1:
            raise ValueError("同一时间只能有一项 in_progress")
        return self


def render(todos: list[dict[str, Any]]) -> str:
    done = sum(t["status"] == "completed" for t in todos)
    lines = [f"{MARK[t['status']]} {t['content']}" for t in todos]
    return "\n".join(lines + [f"（{done}/{len(todos)} 完成）"])


def pending(state: dict[str, Any]) -> list[dict[str, Any]]:
    return [t for t in state.get("todos", []) if t["status"] != "completed"]


def register_todo(registry: ToolRegistry) -> None:
    def todo_write(a: TodoArgs, ctx: Any) -> list[dict[str, Any]]:
        s = require_session()
        s["todos"] = [i.model_dump() for i in a.items]
        return s["todos"]

    registry.add(Tool(
        "todo_write", "写入 / 更新待办清单。多个子任务时先列计划，每做完一项就更新状态；同一时间只能有一项 in_progress",
        TodoArgs, todo_write, downstream="会话状态", group="core", execution_mode="sequential", to_content=render,
    ))


def nag_text(state: dict[str, Any]) -> str:
    items = "；".join(t["content"] for t in pending(state))
    return f"\n<reminder>待办里还有没完成的项：{items}。做完一项就用 todo_write 更新状态。</reminder>"
