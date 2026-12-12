"""截止日期提醒 Agent（论文投稿、作业、报名……）。

和购物 Agent 共用同一个通用 harness（agent_harness），自己只写这些：

| 部分 | 内容 |
| --- | --- |
| 工具 | add_deadline（写）、list_deadlines（读）、remove_deadline（写，需要用户确认） |
| skill | skill_library/deadline_tracking/SKILL.md |
| 模型 | DeadlinePolicy：确定性的规则策略（离线、可测）；也可以换成 OpenAIModel |
| 门控 | permission_hook：remove_deadline 设为 confirm；confirmation_hook 处理“确认” |
| 主动提醒 | due_soon()：给定日期，找出 N 天内到期的事项（由定时任务 / 心跳调用，不需要用户先开口） |

代码量：工具 + 策略 + 组装一共不到 250 行，主循环、门控、skill 加载、会话存储、trace 都是现成的。
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, Field

from agent_harness.loop import Agent, AgentHooks
from agent_harness.model import AssistantMessage, Model, ModelRequest, ToolCallRequest
from agent_harness.permissions import confirmation_hook, permission_hook
from agent_harness.skills import SkillLibrary, register_load_skill
from agent_harness.store import KVStore
from agent_harness.tools import ToolContext, ToolHooks, ToolRegistry, skill_allowlist_hook

SKILL_DIR = Path(__file__).resolve().parent / "skill_library"
NS = "deadlines"

SYSTEM_PROMPT = """你是用户的截止日期助手，帮他记录、查看、删除截止日期，并在到期前提醒。
- 日期只能来自用户的话或工具结果，不要编造；用户没说日期就先问；
- 删除需要用户确认。"""


@dataclass
class DeadlineSettings:
    tool_timeout_ms: int = 2000
    tool_retries: int = 1
    tool_backoff_ms: float = 20.0
    tool_concurrency: int = 4
    parallel_tools: bool = True
    max_steps: int = 8
    max_stop_retries: int = 1
    todo_nag_every: int = 3
    horizon_days: int = 30


@dataclass
class DeadlineContext(ToolContext):
    store: KVStore | None = None
    today: Callable[[], date] = date.today


# ---------- 存储 ----------


def _items(store: KVStore, user_id: str) -> list[dict[str, Any]]:
    return sorted((it.value for it in store.search((NS, user_id), limit=1000)), key=lambda d: d["due"])


def due_soon(store: KVStore, user_id: str, today: date, days: int = 7) -> list[dict[str, Any]]:
    """主动提醒用：today 起 days 天内到期、还没过期的事项。"""
    end = today + timedelta(days=days)
    return [d | {"days_left": (date.fromisoformat(d["due"]) - today).days}
            for d in _items(store, user_id) if today <= date.fromisoformat(d["due"]) <= end]


# ---------- 工具 ----------

REGISTRY = ToolRegistry()


def _session_user() -> str:
    from agent_harness.tools import require_session

    return require_session()["user_id"]


class AddArgs(BaseModel):
    title: str = Field(min_length=1, max_length=80, description="事项名称，如“ICLR 投稿”")
    due: date = Field(description="截止日期，YYYY-MM-DD")
    note: str = Field("", max_length=200)


@REGISTRY.tool("add_deadline", "记录一个截止日期", AddArgs, downstream="KV 存储", idempotent=False, execution_mode="sequential",
               to_content=lambda d: f"已记录：{d['title']}，截止 {d['due']}")
def add_deadline(a: AddArgs, ctx: DeadlineContext) -> dict[str, Any]:
    item = {"id": uuid.uuid4().hex[:6], "title": a.title, "due": a.due.isoformat(), "note": a.note}
    ctx.store.put((NS, _session_user()), item["id"], item)
    return item


class ListArgs(BaseModel):
    within_days: int | None = Field(None, ge=1, le=366, description="只看未来多少天内的；不传就看全部未过期的")


@REGISTRY.tool("list_deadlines", "列出截止日期（按日期排序，标出剩余天数）", ListArgs, downstream="KV 存储",
               to_content=lambda xs: "；".join(f"{d['title']} {d['due']}（还剩 {d['days_left']} 天）" for d in xs) or "没有")
def list_deadlines(a: ListArgs, ctx: DeadlineContext) -> list[dict[str, Any]]:
    today = ctx.today()
    days = a.within_days if a.within_days is not None else 3660
    return due_soon(ctx.store, _session_user(), today, days)


class RemoveArgs(BaseModel):
    title: str = Field(min_length=1, description="要删除的事项名称（包含即可）")


@REGISTRY.tool("remove_deadline", "删除一个截止日期（需要用户确认）", RemoveArgs, downstream="KV 存储", idempotent=False,
               execution_mode="sequential", to_content=lambda d: f"已删除：{d['title']}")
def remove_deadline(a: RemoveArgs, ctx: DeadlineContext) -> dict[str, Any]:
    user = _session_user()
    hit = next((d for d in _items(ctx.store, user) if a.title in d["title"]), None)
    if hit is None:
        raise KeyError(f"没有找到「{a.title}」")
    ctx.store.delete((NS, user), hit["id"])
    return hit


# ---------- 规则策略 ----------

ISO_RE = re.compile(r"(\d{4})-(\d{1,2})-(\d{1,2})")
CN_RE = re.compile(r"(\d{1,2})\s*月\s*(\d{1,2})\s*[日号]")
LIST_RE = re.compile(r"有哪些|还有什么|列出|看看|查看|最近|快到")
REMOVE_RE = re.compile(r"删掉|删除|取消|去掉")
FILLER_RE = re.compile(r"帮我|提醒我|记一下|记下|记录|一下|的?截止(日期|时间)?|deadline|ddl|是|在|到|[，,。.！!]", re.I)


def parse_date(text: str, today: date) -> date | None:
    if m := ISO_RE.search(text):
        return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    if m := CN_RE.search(text):
        d = date(today.year, int(m.group(1)), int(m.group(2)))
        return d if d >= today else date(today.year + 1, d.month, d.day)
    return None


class DeadlinePolicy:
    """确定性的“模型”：第 1 步加载 skill，第 2 步调业务工具，第 3 步根据工具结果回复。

    skill 声明的工具要等 load_skill 之后的那一步才能用（门控按每一步开始时的 skill 算白名单），
    所以加载 skill 和调业务工具不能放在同一步。
    """

    name = "deadline-rules"
    deterministic = True

    def __init__(self, today: Callable[[], date] = date.today):
        self.today = today

    async def complete(self, req: ModelRequest) -> AssistantMessage:
        s = req.session
        if req.step == 1:
            call = self._decide(s)
            if call is None:
                return AssistantMessage(text="要记录哪个事项、截止日期是哪天？比如“ICLR 投稿 2027-01-30 截止”。")
            s["_next_call"] = call
            return self._calls([("load_skill", {"name": "deadline_tracking"})])
        if req.step == 2 and s.get("_next_call"):
            return self._calls([s.pop("_next_call")])
        return AssistantMessage(text=self._reply(req.messages))

    def _decide(self, s: dict[str, Any]) -> tuple[str, dict] | None:
        q = s["query"]
        if s.get("confirmed_tools") and s.get("pending_confirmation"):  # 用户刚确认：把被拦下的那次调用再发一次
            pend = s["pending_confirmation"]
            return pend["tool"], pend["args"]
        if REMOVE_RE.search(q):
            return "remove_deadline", {"title": FILLER_RE.sub("", REMOVE_RE.sub("", q)).strip()}
        due = parse_date(q, self.today())
        if due is not None:
            title = FILLER_RE.sub("", CN_RE.sub("", ISO_RE.sub("", q))).strip() or "未命名事项"
            return "add_deadline", {"title": title, "due": due.isoformat()}
        if LIST_RE.search(q) or re.search(r"截止|deadline|ddl", q, re.I):
            return "list_deadlines", {"within_days": 30}
        return None

    @staticmethod
    def _calls(calls: list[tuple[str, dict]]) -> AssistantMessage:
        return AssistantMessage(tool_calls=[ToolCallRequest(f"d{i}", n, a) for i, (n, a) in enumerate(calls)])

    @staticmethod
    def _reply(messages: list[dict[str, Any]]) -> str:
        last = [m for m in messages if m["role"] == "tool" and m["name"] != "load_skill"][-1]["content"]
        if last.startswith("[forbidden]") and "需要用户确认" in last:
            title = re.search(r"'title': '([^']+)'", last)
            return f"要删除「{title.group(1) if title else '这一项'}」吗？回复“确认”就删。"
        if last.startswith("["):
            return f"没办成：{last.split('] ', 1)[-1]}"
        return last if last != "没有" else "最近没有要到期的事项。"


# ---------- 组装 ----------


class DeadlineAgent(Agent):
    def __init__(self, settings: DeadlineSettings | None = None, store: KVStore | None = None, model: Model | None = None,
                 today: Callable[[], date] = date.today):
        settings = settings or DeadlineSettings()
        self.store = store if store is not None else KVStore()
        self.today = today
        library = SkillLibrary(SKILL_DIR)
        registry = ToolRegistry()
        registry.tools.update(REGISTRY.tools)
        register_load_skill(registry, library)
        ctx = DeadlineContext(
            settings, registry,
            ToolHooks(before=[skill_allowlist_hook, permission_hook({"remove_deadline": "confirm"})]),
            store=self.store, today=today,
        )
        super().__init__(
            name="deadline", model=model or DeadlinePolicy(today), tool_ctx=ctx, settings=settings,
            system_prompt=SYSTEM_PROMPT, skills=library, core_tools=("load_skill", "todo_write"),
            hooks=AgentHooks(user_prompt_submit=[confirmation_hook]),
        )

    def proactive(self, user_id: str, days: int = 7) -> list[str]:
        """主动提醒：不等用户开口，定时任务每天调一次。"""
        return [f"「{d['title']}」{d['due']} 截止，还剩 {d['days_left']} 天" for d in due_soon(self.store, user_id, self.today(), days)]


def build_deadline_agent(**kw: Any) -> DeadlineAgent:
    return DeadlineAgent(**kw)
