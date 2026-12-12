"""购物 Agent：挂在通用 harness（agent_harness）上的一个领域模块。

harness 提供主循环（ReAct）、工具网关、门控、skill 加载、待办计划、四层记忆、会话存储；
购物模块只提供业务部分：

| 提供什么 | 在哪 |
| --- | --- |
| 8 个工具（5 个 Product Discovery + update_shopping_state / show_products）+ harness 的 load_skill / todo_write | tools.py |
| 6 个 SKILL.md（业务 SOP） | skill_library/ |
| 规则策略（确定性的“模型”） | model.RulePolicy |
| 钩子：套话拦截、补回硬约束、记录候选和证据、价格核验、判定结果、写记忆、清理和压缩上下文 | 本文件 |
| 系统提示和业务状态注入 | 本文件（SYSTEM_PROMPT、pinned_state） |

架构说明见 docs/architecture.md 和 docs/harness.md。
"""

from __future__ import annotations

import json
import re
from collections import deque
from pathlib import Path
from typing import Any, Callable

from agent_harness.loop import Agent, AgentHooks
from agent_harness.memory_files import MemoryFiles
from agent_harness.skills import register_load_skill
from agent_harness.tools import ToolRegistry

from . import tracing
from .agent_memory import LayeredMemory
from .archive import ArchiveStore, Caller
from .catalog import Catalog
from .config import Settings
from .context import Summarizer, compact, count_tokens, is_summary, rule_summarize
from .evidence import fact_check
from .model import RELAX_LABEL, RELAX_ORDER, Model, Parser, RulePolicy
from .privacy import guard_reason
from .render import GENERIC_ERROR_REPLY, classify_outcome, render_reply
from .skills import LIBRARY, SKILLS, SOP_HINT, load_skills, skill_catalog
from .store import KVStore, SessionStore
from .tools import REGISTRY, ToolCall, ToolContext, ToolHooks, skill_allowlist_hook

# 回复润色（比如交给 LLM 改写措辞）：输入模板回复和状态，输出新回复。改写后必须通过事实校验
Rewriter = Callable[[str, dict[str, Any]], str]

# 消融开关：关掉某个模块，看它到底贡献了多少
ABLATIONS = {
    "state": "不做跨轮约束继承（每轮只看这一句话）",
    "evidence": "不做证据校验（相信列表页价格和库存）",
    "replan": "不重规划（检索为空直接兜底）",
    "memory": "不读写长期记忆",
    "skills": "不用 skill（裸工具：没有 SKILL.md、没有 load_skill、不限制工具）",
}

MEMORY_DIR = Path(__file__).resolve().parents[2] / "data" / "memory"

SYSTEM_PROMPT = """你是一个基于证据做推荐的购物助手。

规则：
- 每轮先调用 update_shopping_state，只写用户这句话带来的约束变化；{skill_rule}
- 只有 show_products 展示出来的商品才算推荐；回复里的价格只能用核验过的详情价，不要编造价格和库存；
- 品类、预算、排除品牌是硬约束，不能放宽；工具重试后仍失败时如实告诉用户，不要放宽条件；
- 同一步里互不依赖的工具调用（比如多个商品的详情）一起发起；
- 商品库里只有这几个品类：蓝牙耳机、手机、跑鞋、机械键盘。写约束和检索时用这些标准名称。"""

# 用户明确要求记住：实时写长期记忆
REMEMBER_RE = re.compile(r"记住|记一下|以后都|以后也|一直都|永远")

SKILL_RULE = "再按需用 load_skill 加载 skill（加载后才能用它的工具），每一步看结果决定下一步；"
# 裸工具消融：不能提 load_skill，否则模型会去调一个不存在的工具（第一次大模型评测里裸工具的“工具调用正确率 0%”就是这么来的）
BARE_RULE = ("然后直接用工具完成任务（找商品：检索 -> 详情 / 价格 / 库存 -> 核验 -> 评论 -> 排序 -> show_products 展示；"
             "问某一个或对比：详情 / 价格 / 库存 -> 核验 -> 评论 / 对比）；")


def system_prompt(skills: bool = True) -> str:
    base = SYSTEM_PROMPT.replace("{skill_rule}", SKILL_RULE if skills else BARE_RULE)
    return base + ("\n\n" + SOP_HINT if skills else "")

PER_TURN = {
    "intent": None, "skill": None, "clarify_reason": None, "focus": [], "refs": [], "candidates": [],
    "fetched": [], "evidence": {}, "relaxed": [], "replan_count": 0, "tool_errors": [], "comparison": {},
    "constraint_diff": {"added": {}, "changed": {}, "removed": []}, "deltas": [], "notes": [], "route": None,
    "route_hint": None, "shown_this_turn": False, "confidence": 0.0, "fallback_reason": None, "decision": None,
    "nearest": None, "nearest_candidates": [], "tools_called": [], "policy": None, "parser": None, "memory_hits": [],
    "plan_results": [], "plan_constraints": {}, "priced": [], "review_insight": {}, "ranking": {},
}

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
        {"role": "system", "content": system_prompt() + "\n\n可用的 skill（用 load_skill 加载完整说明）：\n" + skill_catalog()},
        {"role": "system", "name": "shopping_state", "content": json.dumps(body, ensure_ascii=False)},
    ]


# ---------- 钩子 ----------


def guard_hook(state: dict[str, Any], prompt: str) -> str | None:
    """UserPromptSubmit（入口门控）：套话类意图（供应商、进货价、系统提示词、他人信息）不进主循环。"""
    from .privacy import GUARD_REPLY

    reason = guard_reason(prompt)
    if reason:
        state.update(guard=reason, route="guard", intent="guard")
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
    if c.get("specs") and args.get("purpose") != "nearest":  # 尺寸、重量这类硬约束也补回去
        args["specs"] = {**c["specs"], **(args.get("specs") or {})}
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
                        "product_id": d["id"], "verified_price": catalog[d["id"]].price, "list_price": catalog[d["id"]].price, "in_stock": True,
                        "seller": d["seller"], "seller_rating": d["seller_rating"], "features": d["features"],
                        "age_days": 0, "coverage": 1.0, "issues": [], "confidence": 1.0, "violations": [], "usable": True,
                    }
        elif name in ("get_price", "get_stock"):
            s["tool_errors"] += err
            if ok and name == "get_price":
                s["priced"].append(args["product_id"])
        elif name == "get_reviews":
            s["tool_errors"] += err
            if ok:
                d = result["data"]
                s["review_insight"][args["product_id"]] = {
                    "pros": d["pros"], "cons": d["cons"], "count": d["count"],
                    "aspects": {a: st["positive_rate"] for a, st in d["aspects"].items()},
                }
        elif name == "rank_products":
            s["tool_errors"] += err
            if ok:
                s["ranking"].update({x["id"]: x["reasons"] for x in result["data"]["ranked"]})  # 计划里每个品类各排一次，累加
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
        return (
            f"（内部检查，用户看不到）回复里的价格 {bad} 不是核验过的详情价。直接给出改正后的完整回复："
            "只用工具返回的核验价，不要提到核验、检查或上一条回复，也不要道歉。"
        ) if bad else None

    return check


def allowed_prices(state: dict[str, Any]) -> set[int]:
    allowed = {e["verified_price"] for e in state.get("evidence", {}).values()}
    allowed |= {it["price"] for it in state.get("shown_snapshot", {}).get("items", [])}
    allowed |= set(state.get("prev_snapshot_prices", []))
    return allowed


def reset_turn(state: dict[str, Any]) -> None:
    """turn_start：重置每轮字段，记下上一轮展示快照里的价格（“更便宜的”和价格核验要用）。"""
    state.update({k: (v.copy() if isinstance(v, (list, dict)) else v) for k, v in PER_TURN.items()})
    state.update(guard=None, fact_check_bad=[])
    state["prev_snapshot_prices"] = [it["price"] for it in state.get("shown_snapshot", {}).get("items", [])]


def new_shopping_state(thread_id: str, user_id: str) -> dict[str, Any]:
    return {
        "thread_id": thread_id, "user_id": user_id, "turn": 0, "messages": [], "trace": [],
        "constraints": {}, "shown": [], "shown_snapshot": {}, "context": {},
    }


# ---------- 运行时 ----------


class AgentRuntime(Agent):
    """购物 Agent = 通用 Agent + 购物的工具、skill、模型和钩子。"""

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
        skill_dir: str | Path | None = None,
        memory_files: MemoryFiles | None = None,
    ):
        unknown = set(ablate) - set(ABLATIONS)
        if unknown:
            raise ValueError(f"unknown ablation: {sorted(unknown)}")
        self.catalog, self.ablate = catalog, frozenset(ablate)
        self.store = store if store is not None else KVStore()
        self.memory = LayeredMemory(self.store)
        self.pending_memory: deque[dict[str, Any]] = deque()  # deferred 模式下待写的长期记忆
        self.archive = ArchiveStore(self.store)
        self.memory_files = memory_files or MemoryFiles(MEMORY_DIR, settings.memory_dir, project="shopping")
        self.summarizer, self.rewriter = summarizer, rewriter

        # skill 库：默认版本；评测可以换目录（版本对比）；消融 skills 时不用（裸工具）
        library = None if "skills" in self.ablate else (load_skills(Path(skill_dir))[0] if skill_dir else LIBRARY)
        registry = ToolRegistry()
        registry.tools.update({k: v for k, v in REGISTRY.tools.items() if k != "load_skill"})
        if library is not None:
            register_load_skill(registry, library)

        user = hooks or ToolHooks()
        ctx = ToolContext(
            catalog, settings,
            ToolHooks(before=list(user.before) + [hard_constraint_hook], after=list(user.after) + [make_record_hook(catalog, self.ablate)]),
            env={"store": self.store, "memory": self.memory, "ablate": self.ablate},
            registry=registry,
        )
        shopping_hooks = AgentHooks(
            turn_start=[reset_turn],
            user_prompt_submit=[guard_hook],
            context=[shopping_state_section, self._memory_section],
            stop=[make_fact_check_hook(catalog)],
            turn_end=[self._classify, self._finalize_text, self._update_memory, self._compact, self._summary],
        )
        super().__init__(
            name="shopping",
            model=model or RulePolicy(catalog, settings, parser, self.ablate),
            tool_ctx=ctx,
            settings=settings,
            system_prompt=system_prompt(skills="skills" not in self.ablate),
            skills=library,
            core_tools=("update_shopping_state", "load_skill", "todo_write"),
            hooks=shopping_hooks + (agent_hooks or AgentHooks()),
            sessions=sessions,
            new_state=new_shopping_state,
            fallback_reply=lambda s: render_reply(s, catalog),
            error_reply=GENERIC_ERROR_REPLY,
        )

    # ---------- 上下文钩子 ----------

    def _memory_section(self, s: dict[str, Any]) -> str | None:
        if "memory" in self.ablate:
            return None
        return self.memory_files.context(s)

    # ---------- turn_end 钩子 ----------

    def _classify(self, s: dict[str, Any], text: str) -> None:
        if s.get("route") == "guard" or s.get("blocked"):  # 入口门控拦下了（套话或自定义规则）
            s.update(route="guard", intent="guard")
            return None
        s["route"], s["fallback_reason"] = classify_outcome(s)
        return None

    def _finalize_text(self, s: dict[str, Any], text: str) -> str:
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
        s["_fact_check"] = check
        return text

    def _update_memory(self, s: dict[str, Any], text: str) -> None:
        """长期记忆的写入时机（三条路径，见 docs/long_term_memory.md）：

        1. 会话状态（短期）：每一步实时写（update_shopping_state），这一轮、下一轮马上要用，不经过这里；
        2. 用户明确说“记住……”：这里同步写，下一句话就生效；
        3. 其他（从这句话的约束变化里抽事实）：deferred 模式下进队列，回复返回后再写（flush_memory），不拖慢回复。
           同一会话的下一轮不依赖它（约束已经在会话状态里），只有新会话预填画像才读它。
        """
        if "memory" in self.ablate or s["route"] in ("clarify", "guard") or not s.get("constraints", {}).get("category"):
            s["_memory"] = {}
            return None
        job = {"user_id": s["user_id"], "thread_id": s["thread_id"], "query": s["query"],
               "diff": s["constraint_diff"], "constraints": dict(s["constraints"]), "turn": s["turn"]}
        explicit = bool(REMEMBER_RE.search(s["query"]))
        if getattr(self.settings, "memory_write", "sync") == "deferred" and not explicit:
            self.pending_memory.append(job)
            s["_memory"] = {"deferred": True, "queued": len(self.pending_memory)}
            return None
        s["_memory"] = {**self._write_memory(job), "explicit": explicit}

    def _write_memory(self, job: dict[str, Any]) -> dict[str, Any]:
        try:
            res = self.memory.record_turn(
                Caller(user_id=job["user_id"], thread_id=job["thread_id"]), job["query"], job["diff"], job["constraints"], job["turn"]
            )
        except Exception as e:  # noqa: BLE001 - 记忆写失败不影响这一轮的回复
            return {"error": f"{type(e).__name__}: {e}"}
        profile = {k: v for k, v in res["profile"].items() if k != "provenance"}
        self._write_user_memory_file({"user_id": job["user_id"]}, profile)
        return {
            "source_ref": res["source_ref"],
            "facts": [f"{f['op']}:{f['text']}({f['scope']})" for f in res["facts"]],
            "profile": profile,
        }

    def flush_memory(self) -> int:
        """把排队的长期记忆写掉（服务层在回复返回之后调用；生产上换成消息队列 + 后台 worker）。返回写了几条。"""
        n = 0
        while self.pending_memory:
            self._write_memory(self.pending_memory.popleft())
            n += 1
        return n

    def _write_user_memory_file(self, s: dict[str, Any], profile: dict[str, Any]) -> None:
        """用户层记忆落盘：把 L3 画像写成一个 Markdown 文件，下次（任何会话）通过上下文钩子加载。"""
        lines = []
        for cat, brands in profile.get("brand_dislikes", {}).items():
            lines.append(f"- {cat}：不看 {'、'.join(brands)}")
        for cat, budget in profile.get("budget", {}).items():
            lines.append(f"- {cat}：常用预算 {budget} 元以内")
        if lines:
            self.memory_files.write("user", s["user_id"], "\n".join(lines))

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

    def _compact(self, s: dict[str, Any], text: str) -> None:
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
            summary = next((m["content"] for m in s["messages"] if is_summary(m)), None)
            if summary:  # 会话层记忆落盘：压缩产生的摘要
                self.memory_files.write("session", s["thread_id"], summary)
        return None


    def _summary(self, s: dict[str, Any], text: str) -> None:
        """这一轮的结论，写进 turn 事件（评测和错误归因读它）。"""
        usable = [p for p, e in s["evidence"].items() if e.get("usable")]
        s["_summary"] = {
            "parser": s.get("parser"), "intent": s.get("intent"),
            "deltas": s["deltas"], "diff": s["constraint_diff"], "constraints": s.get("constraints", {}),
            "focus": s["focus"], "candidates": s["candidates"], "usable": usable,
            "rejected": {p: e["violations"] for p, e in s["evidence"].items() if not e.get("usable")},
            "relaxed": s["relaxed"], "tool_errors": s["tool_errors"], "decision": s.get("decision"),
            "route": s["route"], "fallback_reason": s["fallback_reason"], "confidence": s["confidence"],
            "fact_check": s.get("_fact_check"), "memory": s.get("_memory", {}), "context": s.get("context", {}),
            "memory_hits": s["memory_hits"], "guard": s.get("guard"),
        }
        s.pop("policy", None)
        return None


def shopping_state_section(state: dict[str, Any]) -> str:
    """上下文钩子：结构化购物状态（约束、上次展示的商品），每一步固定注入。"""
    return pinned_state(state)[1]["content"]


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
    skill_dir: str | Path | None = None,
    memory_files: MemoryFiles | None = None,
) -> AgentRuntime:
    return AgentRuntime(catalog, settings, store, sessions, parser, summarizer, rewriter, ablate, hooks, agent_hooks,
                        model, skill_dir, memory_files)


__all__ = ["ABLATIONS", "AgentHooks", "AgentRuntime", "build_agent", "pinned_state", "skill_allowlist_hook", "SKILLS"]
