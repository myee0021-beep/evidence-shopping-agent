"""通用主循环（ReAct）。所有领域 Agent 共用这一份，领域只提供：工具、skill 库、模型、钩子、系统提示。

参考 pi-agent-core、Claude Code 和 learn-claude-code（s01 agent loop）：

    while True:
        response = model(系统提示 + 对话, 工具列表)        # Reason
        if 没有工具调用: break                              # 给出最终回复
        执行工具（门控 -> 执行 -> 记录），结果追加进对话      # Act -> Observe

这就是 ReAct。Plan（todo_write + 提醒）、Skills（load_skill）、记忆（上下文钩子）都是挂在这个循环上的工具和钩子，
不是另一套执行引擎。

生命周期钩子（AgentHooks）：

| 钩子 | 时机 | 用途 |
| --- | --- | --- |
| turn_start | 一轮开始 | 重置本轮字段 |
| user_prompt_submit | 用户消息进循环之前 | 入口门控：套话拦截、确认授权 |
| context | 每一步调模型之前 | 上下文加载：记忆、业务状态、skill 列表都以“系统提示的一节”的形式加载 |
| PreToolUse / PostToolUse | 每次工具调用前后（ToolHooks） | 工具门控（白名单、权限、参数改写）、结果记录 |
| stop | 模型要结束这一轮时 | 输出门控：不通过就把原因反馈给模型重写 |
| turn_end | 一轮结束 | 判定结果、写记忆、清理和压缩上下文 |

门控（gate）汇总：入口（user_prompt_submit）-> 工具（PreToolUse：白名单、权限、参数）-> 输出（stop）-> 预算（max_steps）。
"""

from __future__ import annotations

import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable

from . import tracing
from .model import Model, ModelRequest
from .skills import SkillLibrary
from .store import SessionStore
from .todo import nag_text, pending
from .tools import acall_tool, gather_limited, maybe_await

GENERIC_ERROR_REPLY = "抱歉，系统暂时出了点问题，请稍后再试。"


@dataclass
class AgentHooks:
    user_prompt_submit: list[Callable] = field(default_factory=list)  # (state, prompt) -> 拦截后的回复 | None
    stop: list[Callable] = field(default_factory=list)  # (state, text) -> 不让结束的原因 | None
    context: list[Callable] = field(default_factory=list)  # (state) -> 系统提示的一节 | None
    turn_start: list[Callable] = field(default_factory=list)  # (state) -> None
    turn_end: list[Callable] = field(default_factory=list)  # (state, text) -> 新的回复 | None；可写 state["_summary"]

    def __add__(self, other: "AgentHooks") -> "AgentHooks":
        return AgentHooks(*(getattr(self, f) + getattr(other, f) for f in self.__dataclass_fields__))


def _new_state(thread_id: str, user_id: str) -> dict[str, Any]:
    return {"thread_id": thread_id, "user_id": user_id, "turn": 0, "messages": [], "trace": []}


class Agent:
    def __init__(
        self,
        *,
        name: str,
        model: Model,
        tool_ctx: Any,
        settings: Any,
        system_prompt: str = "",
        skills: SkillLibrary | None = None,
        core_tools: tuple[str, ...] = ("load_skill", "todo_write"),
        hooks: AgentHooks | None = None,
        sessions: SessionStore | None = None,
        new_state: Callable[[str, str], dict[str, Any]] | None = None,
        fallback_reply: Callable[[dict[str, Any]], str] | None = None,
        error_reply: str = GENERIC_ERROR_REPLY,
    ):
        self.name, self.model, self.ctx, self.settings = name, model, tool_ctx, settings
        self.registry = tool_ctx.registry
        self.system_prompt, self.skills, self.core_tools = system_prompt, skills, core_tools
        if skills is not None:
            skills.check(self.registry)
        self.hooks = hooks or AgentHooks()
        self.sessions = sessions if sessions is not None else SessionStore()
        self._new_state = new_state or _new_state
        self.fallback_reply = fallback_reply or (lambda s: error_reply)
        self.error_reply = error_reply
        # 没有 skill 库（“裸工具”）时不暴露 load_skill
        self.tool_schemas = [t.schema() for t in self.registry.tools.values() if skills is not None or t.name != "load_skill"]
        self._schema_by_name = {sc["function"]["name"]: sc for sc in self.tool_schemas}

    def visible_tools(self, s: dict[str, Any]) -> list[dict[str, Any]]:
        """这一步给模型看哪些工具的 schema。

        - "all"：全部工具（工具少时最简单，模型一眼看到全貌；没加载 skill 就调，会被门控拒绝并告诉它原因）；
        - "skill"：只给核心工具 + 当前 skill 声明的工具。工具多了（几十上百个）以后，schema 本身就是大头 token，
          而且选项越多越容易选错；skill 列表负责“有哪些能力”，加载了才看到具体工具（工具也渐进披露）。
        """
        mode = getattr(self.settings, "tool_exposure", "all")
        allowed = self.allowed(s)
        if mode != "skill" or allowed is None:
            return self.tool_schemas
        return [sc for name, sc in self._schema_by_name.items() if name in allowed]

    # ---------- 对外接口 ----------

    def invoke(self, inputs: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
        async def once() -> dict[str, Any]:
            try:
                return await self.ainvoke(inputs, config)
            finally:
                # 同步入口每轮一个新事件循环：在循环关掉之前把这个循环里的模型客户端关掉。
                # 不关的话，旧客户端被回收时会把关连接的回调排到已经关掉的循环上，打出 “Event loop is closed”
                close = getattr(self.model, "aclose_loop_client", None)
                if close is not None:
                    await close()

        return tracing.run_sync(once())

    async def ainvoke(self, inputs: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
        conf = config.get("configurable", {})
        return await self.run_turn(conf.get("thread_id", "default"), inputs["user_id"], inputs["query"], conf.get("request_id"))

    def state(self, thread_id: str) -> dict[str, Any]:
        return self.sessions.latest(thread_id) or {}

    def fork(self, thread_id: str, turn: int, new_thread_id: str) -> bool:
        """把第 turn 轮结束时的会话状态复制成一个新会话（参考 pi 的 /fork）。"""
        snap = self.sessions.at_turn(thread_id, turn)
        if snap is None:
            return False
        snap["thread_id"] = new_thread_id
        self.sessions.save(new_thread_id, snap)
        return True

    def build_system(self, s: dict[str, Any]) -> str:
        """系统提示 = 基础指令 + skill 列表（渐进加载第一层）+ 上下文钩子加载的各节（记忆、业务状态……）。"""
        parts = [self.system_prompt]
        if self.skills is not None:
            parts.append("可用的 skill（用 load_skill 加载完整说明）：\n" + self.skills.catalog())
        for hook in self.hooks.context:
            section = hook(s)
            if section:
                parts.append(section)
        return "\n\n".join(p for p in parts if p)

    def allowed(self, s: dict[str, Any]) -> frozenset[str] | None:
        """当前可用工具：核心工具 + 这一轮已经加载过的所有 skill 的工具。没有 skill 库（裸工具）时不限制。

        按“这一轮加载过的”而不是“最后加载的那一个”算：找商品时过滤完没有可推荐的，要回到 Discovery 重新检索；
        计划模式下第二个品类也要再检索。只认最后一个 skill 时，模型得为此再花一步重新加载（第一次第二版评测里，
        多品类请求在 product_recommendation 下调 search_products 被拒，20 步用完了）。
        """
        if self.skills is None:
            return None
        loaded = list(s.get("skills_used") or []) or ([s["skill"]] if s.get("skill") else [])
        return self.skills.allowed_tools(loaded, self.core_tools)

    # ---------- 一轮 ----------

    async def run_turn(self, thread_id: str, user_id: str, query: str, request_id: str | None = None) -> dict[str, Any]:
        start = time.perf_counter()
        s = self.sessions.latest(thread_id) or self._new_state(thread_id, user_id)
        s["turn"] += 1
        s.update(thread_id=thread_id, user_id=user_id, query=query, skill=None, skills_used=[], tools_called=[], _todo_rounds=0, blocked=False)
        trace_id = request_id or tracing.trace_id_var.get()
        events: list[dict[str, Any]] = []
        status, error = "ok", None
        token = tracing.session_var.set(s)
        try:
            with tracing.scope(trace_id=trace_id, turn=s["turn"], node="loop", skill=None, span=tracing.new_span_id()):
                for hook in self.hooks.turn_start:
                    hook(s)
                s["messages"].append({"role": "user", "content": query})
                blocked = None
                for hook in self.hooks.user_prompt_submit:
                    blocked = await maybe_await(hook(s, query))
                    if blocked:
                        break
                if blocked:
                    events.append({**tracing.current(), "type": "hook", "hook": "UserPromptSubmit", "blocked": s.get("guard") or blocked})
                    text = blocked
                    s["messages"].append({"role": "assistant", "content": text})
                    s["blocked"] = True
                else:
                    try:
                        text = await self._loop(s, events)
                    except Exception as e:  # noqa: BLE001 - 模型或循环本身出错：安全兜底，记 trace
                        status, error = "error", f"{type(e).__name__}: {e}"
                        s["_traceback"] = traceback.format_exc(limit=-8)
                        text = self.error_reply
                        s["messages"].append({"role": "assistant", "content": text})
                s["_loop_error"] = error
                for hook in self.hooks.turn_end:
                    new = await maybe_await(hook(s, text))
                    if isinstance(new, str):
                        text = new
                s["response"] = text
                await tracing.emit("message_end", role="assistant", content=text, route=s.get("route"))
                events.append({
                    **tracing.current(), "type": "turn", "agent": self.name, "status": status, "error": error,
                    "latency_ms": round((time.perf_counter() - start) * 1000, 2), "model": self.model.name,
                    "steps": sum(1 for e in events if e["type"] == "step"), "skill": s.get("skill"), "skills_used": s.get("skills_used", []),
                    "todos": s.get("todos", []),
                    **({"traceback": s.pop("_traceback")} if s.get("_traceback") else {}),
                    **s.pop("_summary", {}),
                })
        finally:
            tracing.session_var.reset(token)
        s["trace"] = s.get("trace", []) + events
        for k in [k for k in s if k.startswith("_")]:
            s.pop(k)
        self.sessions.save(thread_id, s)
        return s

    async def _loop(self, s: dict[str, Any], events: list[dict[str, Any]]) -> str:
        stop_retries = 0
        deterministic = getattr(self.model, "deterministic", False)
        nag_every = getattr(self.settings, "todo_nag_every", 3)
        for step in range(1, self.settings.max_steps + 1):
            allowed = (lambda: self.allowed(s)) if self.skills is not None else None
            with tracing.scope(node=f"step-{step}", skill=s.get("skill"), allowed_tools=allowed, span=tracing.new_span_id()):
                await tracing.emit("turn_start", step=step)
                t0 = time.perf_counter()
                msg = await self.model.complete(
                    ModelRequest(system=self.build_system(s), messages=s["messages"], tools=self.visible_tools(s), session=s, step=step)
                )
                s["messages"].append(msg.to_message())
                events.append({
                    **tracing.current(), "type": "step", "step": step, "status": "ok", "span": tracing.span_var.get(),
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                    "tool_calls": [c.name for c in msg.tool_calls], "has_text": bool(msg.text), "usage": msg.usage,
                })
                if not msg.tool_calls:
                    reason = None
                    for hook in self.hooks.stop:  # 输出门控
                        reason = await maybe_await(hook(s, msg.text))
                        if reason:
                            break
                    if reason and stop_retries < self.settings.max_stop_retries and not deterministic:
                        stop_retries += 1
                        events.append({**tracing.current(), "type": "hook", "hook": "Stop", "blocked": reason})
                        # 循环内部的反馈，不是用户说的话：打上标记，轮次切分和历史清理都会跳过它
                        s["messages"].append({"role": "user", "name": "stop_hook", "content": f"[Stop hook] {reason}"})
                        await tracing.emit("turn_end", step=step)
                        continue
                    await tracing.emit("turn_end", step=step)
                    return msg.text if not reason or deterministic else self.fallback_reply(s)
                t1 = time.perf_counter()
                results = await self._execute(msg.tool_calls)
                events[-1]["tools_ms"] = round((time.perf_counter() - t1) * 1000, 2)
                for call, res in zip(msg.tool_calls, results):
                    s["tools_called"].append(call.name)
                    s["messages"].append({"role": "tool", "tool_call_id": call.id, "name": call.name, "content": res["content"]})
                    events.append(res["event"])
                # Plan 提醒：还有没做完的待办，模型却连续几步没更新，就在工具结果后面塞一条提醒
                if "todo_write" in {c.name for c in msg.tool_calls}:
                    s["_todo_rounds"] = 0
                elif pending(s):
                    s["_todo_rounds"] = s.get("_todo_rounds", 0) + 1
                    if s["_todo_rounds"] >= nag_every:
                        s["messages"][-1]["content"] += nag_text(s)
                        s["_todo_rounds"] = 0
                        events.append({**tracing.current(), "type": "hook", "hook": "TodoNag", "blocked": [t["content"] for t in pending(s)]})
                await tracing.emit("turn_end", step=step, tool_results=[r["ok"] for r in results])
        events.append({**tracing.current(), "type": "hook", "hook": "MaxSteps", "blocked": self.settings.max_steps})  # 预算门控
        text = self.fallback_reply(s)
        s["messages"].append({"role": "assistant", "content": text})
        return text

    async def _execute(self, calls: list) -> list[dict[str, Any]]:
        """一步里的多个工具调用，按顺序分段：串行工具（改状态的：load_skill、update_shopping_state……）单独按顺序执行，
        相邻的并行工具成一批并发（信号量限流）。比如 [load_skill, 详情×5, 价格×5] 是先加载 skill，再 10 个并发。
        结果顺序和调用顺序一致。"""
        reg = self.registry
        allow_parallel = getattr(self.settings, "parallel_tools", True)
        results: list[dict[str, Any]] = []
        batch: list = []

        async def flush() -> None:
            if not batch:
                return
            jobs = [lambda c=c: acall_tool(c.name, c.args, self.ctx) for c in batch]
            if allow_parallel and len(jobs) > 1:
                results.extend(await gather_limited(jobs, self.settings.tool_concurrency))
            else:
                results.extend([await job() for job in jobs])
            batch.clear()

        for c in calls:
            if c.name in reg and reg[c.name].execution_mode == "parallel":
                batch.append(c)
                continue
            await flush()
            results.append(await acall_tool(c.name, c.args, self.ctx))
        await flush()
        return results
