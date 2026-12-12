"""主循环：参考 pi-agent-core 和 Claude Code 的 agent loop。

    用户消息
      -> UserPromptSubmit 钩子（套话直接拦截，不进循环）
      -> 循环：
           模型（RulePolicy 或大模型）看 系统提示 + 对话 + 工具列表，返回 文本 和/或 工具调用
           有工具调用：
             每个调用过 PreToolUse 钩子（skill 白名单、硬约束不许丢）-> 执行（并行或串行）-> PostToolUse 钩子（记录候选、证据）
             工具结果作为 tool 消息追加进对话，进入下一步
           没有工具调用：
             Stop 钩子（回复里的价格必须核验过；不通过就把原因反馈给模型再来一次）-> 结束
      -> 判定路由（render.classify_outcome）、写长期记忆、按 token 预算压缩对话
      -> 保存这一轮的会话快照（续聊、分叉都从这里读）

和改造前（LangGraph 执行图）的区别：
- 执行顺序不再写死在图里，而是由模型每一步决定；规则策略和大模型走同一个循环；
- “先检索、再拉详情、再核验”这些约束从图的边变成了 skill 说明（SKILL.md）+ 工具白名单 + show_products 的核验；
- 并行从“执行图的一个节点内部用 gather”变成“模型一步发起多个工具调用，循环并行执行”（参考 Claude Code / pi）。

不变的保证：硬约束不放宽（PreToolUse 钩子 + show_products 核验）、只推荐核验过的商品（show_products）、
回复里的价格必须来自证据（Stop 钩子）、tool 失败不抛异常（网关）。
"""

from __future__ import annotations

import inspect
import json
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable

from . import tracing
from .agent_memory import LayeredMemory
from .archive import ArchiveStore, Caller
from .catalog import Catalog
from .config import Settings
from .context import Summarizer, compact, count_tokens, rule_summarize
from .evidence import fact_check
from .model import RELAX_LABEL, RELAX_ORDER, Model, ModelRequest, Parser, RulePolicy
from .privacy import guard_reason
from .render import GENERIC_ERROR_REPLY, classify_outcome, render_reply
from .skills import SKILLS, allowed_tools, check_registry, skill_catalog
from .store import KVStore, SessionStore
from .tools import TOOLS, ToolCall, ToolContext, ToolHooks, acall_tool, gather_limited, skill_allowlist_hook

# 回复润色（比如交给 LLM 改写措辞）：输入模板回复和状态，输出新回复。改写后必须通过事实校验
Rewriter = Callable[[str, dict[str, Any]], str]

# 消融开关：关掉某个模块，看它到底贡献了多少
ABLATIONS = {
    "state": "不做跨轮约束继承（每轮只看这一句话）",
    "evidence": "不做证据校验（相信列表页价格和库存）",
    "replan": "不重规划（检索为空直接兜底）",
    "memory": "不读写长期记忆",
}

SYSTEM_PROMPT = """你是一个基于证据做推荐的购物助手。

规则：
- 每轮先调用 update_shopping_state，只写用户这句话带来的约束变化；再用 load_skill 加载合适的 skill，按它的说明做；
- 只有 show_products 展示出来的商品才算推荐；回复里的价格只能用核验过的详情价，不要编造价格和库存；
- 品类、预算、排除品牌是硬约束，不能放宽；工具重试后仍失败时如实告诉用户，不要放宽条件；
- 同一步里互不依赖的工具调用（比如多个商品的详情）一起发起；
- 商品库里只有这几个品类：蓝牙耳机、手机、跑鞋、机械键盘。写约束和检索时用这些标准名称。"""

# 每轮开始时重置的字段；其余字段（约束、展示快照、对话、trace）跨轮保留
PER_TURN = {
    "intent": None, "skill": None, "clarify_reason": None, "focus": [], "refs": [], "candidates": [],
    "fetched": [], "evidence": {}, "relaxed": [], "replan_count": 0, "tool_errors": [], "comparison": {},
    "constraint_diff": {"added": {}, "changed": {}, "removed": []}, "deltas": [], "notes": [], "route": None,
    "route_hint": None, "shown_this_turn": False, "confidence": 0.0, "fallback_reason": None, "decision": None,
    "nearest": None, "nearest_candidates": [], "tools_called": [], "policy": None, "parser": None, "memory_hits": [],
}

UserPromptHook = Callable[[dict[str, Any], str], "str | None"]  # 返回拦截后的回复；None 放行
StopHook = Callable[[dict[str, Any], str], "str | None"]  # 返回不让结束的原因；None 放行


@dataclass
class AgentHooks:
    """参考 Claude Code 的生命周期钩子。工具前后的 PreToolUse / PostToolUse 在 tools.ToolHooks 里。"""

    user_prompt_submit: list[UserPromptHook] = field(default_factory=list)
    stop: list[StopHook] = field(default_factory=list)


def pinned_state(state: dict[str, Any]) -> list[dict[str, Any]]:
    """每一步固定注入、不参与压缩的部分：系统指令 + skill 列表 + 结构化购物状态。"""
    snap = state.get("shown_snapshot", {})
    items = [f"{it['ord']}. {it['title']}（{it['price']} 元，id={it['id']}）" for it in snap.get("items", [])]
    body = {
        "约束": state.get("constraints", {}),
        "上次展示（序号 -> 商品，第 %s 轮快照）" % snap.get("version", "-"): items,
        "已加载的 skill": state.get("skill"),
    }
    return [
        {"role": "system", "content": SYSTEM_PROMPT + "\n\n可用的 skill（用 load_skill 加载完整说明）：\n" + skill_catalog()},
        {"role": "system", "name": "shopping_state", "content": json.dumps(body, ensure_ascii=False)},
    ]


# ---------- 内置钩子 ----------


def guard_hook(state: dict[str, Any], prompt: str) -> str | None:
    """UserPromptSubmit：套话类意图（供应商、进货价、系统提示词、他人信息）不进主循环。"""
    from .privacy import GUARD_REPLY

    reason = guard_reason(prompt)
    if reason:
        state["guard"] = reason
        return GUARD_REPLY
    return None


def hard_constraint_hook(call: ToolCall) -> dict | None:
    """PreToolUse：检索时把会话里的品类和排除品牌补回参数。模型漏传、传错都会被纠正（改写参数，而不是拒绝）。"""
    s = tracing.session_var.get()
    if s is None or call.name != "search_products":
        return None
    c = s.get("constraints", {})
    args = dict(call.args)
    if c.get("category"):
        args["category"] = c["category"]
    if c.get("brands_exclude"):
        args["brands_exclude"] = sorted(set(args.get("brands_exclude", [])) | set(c["brands_exclude"]))
    return {"args": args} if args != call.args else None


def make_record_hook(catalog: Catalog, ablate: frozenset[str]):
    """PostToolUse：把工具结果记进会话状态（候选、证据、放宽了什么、失败了什么），供下一步决策和最终判定。"""

    def record(call: ToolCall, result: dict[str, Any]) -> None:
        s = tracing.session_var.get()
        if s is None:
            return None
        ok, name, args = result["ok"], call.name, call.args
        err = [] if ok else [{"tool": name, "kind": result["error_kind"]}]
        if name == "search_products":
            if args.get("purpose") == "nearest":
                s["nearest_candidates"] = result["data"] if ok else []
                s["tool_errors"] += err
                return None
            s["candidates"] = result["data"] if ok else []
            s["tool_errors"] = err  # 新一次检索：之前那次的失败不再算数
            c = s.get("constraints", {})
            relaxed = [k for k in RELAX_ORDER if c.get(k) and not args.get(k)]
            for k in relaxed:
                if k not in s["relaxed"]:
                    s["replan_count"] += 1
                    s["notes"].append(f"没有同时满足{RELAX_LABEL[k]}的商品，先放宽{RELAX_LABEL[k]}")
            s["relaxed"] = relaxed
        elif name == "get_product_detail":
            s["tool_errors"] += err
            if ok:
                s["fetched"].append(args["product_id"])
                if "evidence" in ablate:  # 消融：直接相信列表页的价格和库存
                    d = result["data"]
                    s["evidence"][args["product_id"]] = {
                        "product_id": d["id"], "verified_price": d["price"], "list_price": d["price"], "in_stock": True,
                        "seller": d["seller"], "seller_rating": d["seller_rating"], "features": d["features"],
                        "age_days": 0, "coverage": 1.0, "issues": [], "confidence": 1.0, "violations": [], "usable": True,
                    }
        elif name == "verify_evidence":
            s["tool_errors"] += err
            if ok:
                s["evidence"][args["product_id"]] = result["data"]
        elif name == "compare_products":
            s["tool_errors"] += err
            if ok:
                s["comparison"] = result["data"]
        return None

    return record


def make_fact_check_hook(catalog: Catalog):
    """Stop：回复里出现的每个价格都必须来自证据层（本轮证据、展示快照、上一轮快照）。"""

    def check(state: dict[str, Any], text: str) -> str | None:
        bad = fact_check(text, allowed_prices(state))
        state["fact_check_bad"] = bad
        return f"回复里的价格 {bad} 没有经过核验，请只使用工具返回的核验价重新回复" if bad else None

    return check


def allowed_prices(state: dict[str, Any]) -> set[int]:
    allowed = {e["verified_price"] for e in state.get("evidence", {}).values()}
    allowed |= {it["price"] for it in state.get("shown_snapshot", {}).get("items", [])}
    allowed |= set(state.get("prev_snapshot_prices", []))
    return allowed


# ---------- 运行时 ----------


class AgentRuntime:
    def __init__(
        self,
        catalog: Catalog,
        settings: Settings,
        store: KVStore | None = None,
        sessions: SessionStore | None = None,
        parser: Parser | None = None,
        summarizer: Summarizer = rule_summarize,
        rewriter: Rewriter | None = None,
        ablate: frozenset[str] = frozenset(),
        hooks: ToolHooks | None = None,
        agent_hooks: AgentHooks | None = None,
        model: Model | None = None,
    ):
        unknown = set(ablate) - set(ABLATIONS)
        if unknown:
            raise ValueError(f"unknown ablation: {sorted(unknown)}")
        check_registry(set(TOOLS))
        self.catalog, self.settings, self.ablate = catalog, settings, frozenset(ablate)
        self.store = store if store is not None else KVStore()
        self.sessions = sessions if sessions is not None else SessionStore()
        self.memory = LayeredMemory(self.store)
        self.archive = ArchiveStore(self.store)
        self.summarizer, self.rewriter = summarizer, rewriter
        self.model: Model = model or RulePolicy(catalog, settings, parser, self.ablate)
        user = hooks or ToolHooks()
        self.ctx = ToolContext(
            catalog,
            settings,
            ToolHooks(
                before=list(user.before) + [hard_constraint_hook],
                after=list(user.after) + [make_record_hook(catalog, self.ablate)],
            ),
            env={"store": self.store, "memory": self.memory, "ablate": self.ablate},
        )
        ah = agent_hooks or AgentHooks()
        self.user_prompt_hooks = [guard_hook] + list(ah.user_prompt_submit)
        self.stop_hooks = [make_fact_check_hook(catalog)] + list(ah.stop)
        self.tool_schemas = [t.schema() for t in TOOLS.values()]

    # ---------- 对外接口 ----------

    def invoke(self, inputs: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
        return tracing.run_sync(self.ainvoke(inputs, config))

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

    # ---------- 一轮 ----------

    async def run_turn(self, thread_id: str, user_id: str, query: str, request_id: str | None = None) -> dict[str, Any]:
        start = time.perf_counter()
        s = self.sessions.latest(thread_id) or {
            "thread_id": thread_id, "user_id": user_id, "turn": 0, "messages": [], "trace": [],
            "constraints": {}, "shown": [], "shown_snapshot": {}, "context": {},
        }
        s.update({k: (v.copy() if isinstance(v, (list, dict)) else v) for k, v in PER_TURN.items()})
        s["turn"] += 1
        s.update(thread_id=thread_id, user_id=user_id, query=query, guard=None, fact_check_bad=[])
        s["prev_snapshot_prices"] = [it["price"] for it in s.get("shown_snapshot", {}).get("items", [])]
        trace_id = request_id or tracing.trace_id_var.get()
        events: list[dict[str, Any]] = []
        status, error = "ok", None
        token = tracing.session_var.set(s)
        try:
            with tracing.scope(trace_id=trace_id, turn=s["turn"], node="loop", skill=None, span=tracing.new_span_id()):
                s["messages"].append({"role": "user", "content": query})
                blocked = None
                for hook in self.user_prompt_hooks:
                    blocked = await _maybe(hook(s, query))
                    if blocked:
                        break
                if blocked:
                    s.update(route="guard", skill="safety_guard", intent="guard")
                    events.append({**tracing.current(), "type": "hook", "hook": "UserPromptSubmit", "blocked": s.get("guard")})
                    text = blocked
                    s["messages"].append({"role": "assistant", "content": text})
                else:
                    try:
                        text = await self._loop(s, events)
                    except Exception as e:  # noqa: BLE001 - 模型或循环本身出错：安全兜底，记 trace
                        status, error = "error", f"{type(e).__name__}: {e}"
                        s["error_traceback"] = traceback.format_exc(limit=-8)  # 最内层 8 帧，排查第三方库的问题
                        text = GENERIC_ERROR_REPLY
                        s["messages"].append({"role": "assistant", "content": text})
                    route, reason = classify_outcome(s)
                    s["route"], s["fallback_reason"] = route, reason
                text, check = self._finalize_text(s, text)
                s["response"] = text
                await tracing.emit("message_end", role="assistant", content=text, route=s["route"])
                memory = self._update_memory(s)
                ctx_stats = self._compact(s)
                usable = [p for p, e in s["evidence"].items() if e.get("usable")]
                events.append({
                    **tracing.current(), "type": "turn", "status": status, "error": error,
                    "latency_ms": round((time.perf_counter() - start) * 1000, 2), "model": self.model.name,
                    "parser": s.get("parser"), "skill": s.get("skill"), "intent": s.get("intent"),
                    "deltas": s["deltas"], "diff": s["constraint_diff"], "constraints": s.get("constraints", {}),
                    "focus": s["focus"], "candidates": s["candidates"], "usable": usable,
                    "rejected": {p: e["violations"] for p, e in s["evidence"].items() if not e.get("usable")},
                    "relaxed": s["relaxed"], "tool_errors": s["tool_errors"], "decision": s.get("decision"),
                    "route": s["route"], "fallback_reason": s["fallback_reason"], "confidence": s["confidence"],
                    "fact_check": check, "steps": sum(1 for e in events if e["type"] == "step"),
                    "memory": memory, "context": ctx_stats, "memory_hits": s["memory_hits"], "guard": s.get("guard"),
                    **({"traceback": s.pop("error_traceback")} if s.get("error_traceback") else {}),
                })
        finally:
            tracing.session_var.reset(token)
        s["trace"] = s.get("trace", []) + events
        s.pop("policy", None)
        self.sessions.save(thread_id, s)
        return s

    async def _loop(self, s: dict[str, Any], events: list[dict[str, Any]]) -> str:
        stop_retries = 0
        for step in range(1, self.settings.max_steps + 1):
            skill = s.get("skill")
            with tracing.scope(node=f"step-{step}", skill=skill, allowed_tools=allowed_tools(skill), span=tracing.new_span_id()):
                await tracing.emit("turn_start", step=step)
                t0 = time.perf_counter()
                msg = await self.model.complete(
                    ModelRequest(
                        system="\n\n".join(m["content"] for m in pinned_state(s)),
                        messages=s["messages"], tools=self.tool_schemas, session=s, step=step,
                    )
                )
                s["messages"].append(msg.to_message())
                events.append({
                    **tracing.current(), "type": "step", "step": step, "status": "ok", "span": tracing.span_var.get(),
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                    "tool_calls": [c.name for c in msg.tool_calls], "has_text": bool(msg.text), "usage": msg.usage,
                })
                if not msg.tool_calls:
                    reason = None
                    for hook in self.stop_hooks:
                        reason = await _maybe(hook(s, msg.text))
                        if reason:
                            break
                    if reason and stop_retries < self.settings.max_stop_retries and not isinstance(self.model, RulePolicy):
                        stop_retries += 1
                        events.append({**tracing.current(), "type": "hook", "hook": "Stop", "blocked": reason})
                        # 循环内部的反馈，不是用户说的话：打上标记，轮次切分和历史清理都会跳过它
                        s["messages"].append({"role": "user", "name": "stop_hook", "content": f"[Stop hook] {reason}"})
                        await tracing.emit("turn_end", step=step)
                        continue
                    await tracing.emit("turn_end", step=step)
                    return msg.text if not reason or isinstance(self.model, RulePolicy) else render_reply(s, self.catalog)
                t1 = time.perf_counter()
                results = await self._execute(msg.tool_calls)
                events[-1]["tools_ms"] = round((time.perf_counter() - t1) * 1000, 2)  # 这一步所有工具的墙钟时间
                for call, res in zip(msg.tool_calls, results):
                    s["tools_called"].append(call.name)
                    s["messages"].append({"role": "tool", "tool_call_id": call.id, "name": call.name, "content": res["content"]})
                    events.append(res["event"])
                await tracing.emit("turn_end", step=step, tool_results=[r["ok"] for r in results])
        # 步数用完：按当前状态给出安全的回复
        events.append({**tracing.current(), "type": "hook", "hook": "MaxSteps", "blocked": self.settings.max_steps})
        text = render_reply(s, self.catalog)
        s["messages"].append({"role": "assistant", "content": text})
        return text

    async def _execute(self, calls: list) -> list[dict[str, Any]]:
        """一步里的多个工具调用：全部可并行就并行（信号量限流），否则按顺序。结果顺序和调用顺序一致。"""
        parallel = (
            self.settings.parallel_evidence
            and len(calls) > 1
            and all(c.name in TOOLS and TOOLS[c.name].execution_mode == "parallel" for c in calls)
        )
        jobs = [lambda c=c: acall_tool(c.name, c.args, self.ctx) for c in calls]
        if parallel:
            return await gather_limited(jobs, self.settings.tool_concurrency)
        return [await job() for job in jobs]

    # ---------- 一轮结束后 ----------

    def _finalize_text(self, s: dict[str, Any], text: str) -> tuple[str, dict[str, Any]]:
        allowed = allowed_prices(s)
        check: dict[str, Any] = {"ok": True, "rewritten": False}
        if self.rewriter is not None and s["route"] in ("recommend", "caveat", "compare", "detail"):
            candidate = self.rewriter(text, s)
            bad = fact_check(candidate, allowed)
            if bad:
                check = {"ok": False, "rewritten": False, "unverified_prices": bad}
            else:
                text, check = candidate, {"ok": True, "rewritten": True}
        elif bad := fact_check(text, allowed):
            check = {"ok": False, "unverified_prices": bad}
        if s["messages"] and s["messages"][-1].get("role") == "assistant" and not s["messages"][-1].get("tool_calls"):
            s["messages"][-1] = {"role": "assistant", "content": text}
        return text, check

    def _update_memory(self, s: dict[str, Any]) -> dict[str, Any]:
        if "memory" in self.ablate or s["route"] in ("clarify", "guard") or not s.get("constraints", {}).get("category"):
            return {}
        try:
            res = self.memory.record_turn(
                Caller(user_id=s["user_id"], thread_id=s["thread_id"]), s["query"], s["constraint_diff"], s["constraints"], s["turn"]
            )
        except Exception as e:  # noqa: BLE001 - 记忆写失败不影响这一轮的回复
            return {"error": f"{type(e).__name__}: {e}"}
        return {
            "source_ref": res["source_ref"],
            "facts": [f"{f['op']}:{f['text']}({f['scope']})" for f in res["facts"]],
            "profile": {k: v for k, v in res["profile"].items() if k != "provenance"},
        }

    def _clear_tool_history(self, s: dict[str, Any]) -> str | None:
        """把这一轮的工具调用和工具结果归档后移出对话历史，只留用户原话和最终回复。

        下一轮需要的东西（约束、展示快照）都在结构化状态里，每一步固定注入；旧的工具结果留在历史里只占 token。
        归档按会话隔离，需要时用 recall_context 按 ref 取回。
        """
        msgs = s["messages"]
        start = max(i for i, m in enumerate(msgs) if m.get("role") == "user" and m.get("name") != "stop_hook")
        turn_msgs = msgs[start:]

        def internal(m: dict[str, Any]) -> bool:
            return m.get("role") == "tool" or bool(m.get("tool_calls")) or m.get("name") == "stop_hook"

        tool_traffic = [m for m in turn_msgs if internal(m)]
        if not tool_traffic:
            return None
        ref = self.archive.put(
            Caller(user_id=s["user_id"], thread_id=s["thread_id"]), "tool",
            json.dumps(tool_traffic, ensure_ascii=False), meta={"turn": s["turn"]},
        )
        # 被 Stop 钩子打回的那版回复也一起移走，只留最终回复
        kept = [turn_msgs[0], turn_msgs[-1]] if turn_msgs[-1].get("role") == "assistant" else [m for m in turn_msgs if not internal(m)]
        s["messages"] = msgs[:start] + kept
        return ref

    def _compact(self, s: dict[str, Any]) -> dict[str, Any]:
        cleared = self._clear_tool_history(s) if self.settings.clear_tool_history else None
        res = compact(
            s["messages"],
            budget=self.settings.context_budget_tokens,
            pinned_tokens=count_tokens(pinned_state(s)),
            archive=self.archive,
            caller=Caller(user_id=s["user_id"], thread_id=s["thread_id"]),
            summarizer=self.summarizer,
        )
        stats = {
            "status": res.status, "tokens_before": res.tokens_before, "tokens_after": res.tokens_after,
            "refs": res.ref_ids, "tool_history_ref": cleared,
        }
        s["context"] = stats
        if res.changed:
            s["messages"] = list(res.messages)
        return stats


async def _maybe(x: Any) -> Any:
    return await x if inspect.isawaitable(x) else x


def build_agent(
    catalog: Catalog,
    settings: Settings,
    store: KVStore | None = None,
    sessions: SessionStore | None = None,
    parser: Parser | None = None,
    summarizer: Summarizer = rule_summarize,
    rewriter: Rewriter | None = None,
    ablate: frozenset[str] = frozenset(),
    hooks: ToolHooks | None = None,
    agent_hooks: AgentHooks | None = None,
    model: Model | None = None,
) -> AgentRuntime:
    return AgentRuntime(catalog, settings, store, sessions, parser, summarizer, rewriter, ablate, hooks, agent_hooks, model)


__all__ = ["ABLATIONS", "AgentHooks", "AgentRuntime", "build_agent", "pinned_state", "skill_allowlist_hook", "SKILLS"]
