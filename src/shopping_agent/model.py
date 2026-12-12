"""驱动主循环的“模型”。参考 pi-ai 的统一接口：不管背后是谁，都是“给对话和工具，返回文本和工具调用”。

| 实现 | 什么时候用 | 怎么决定下一步 |
| --- | --- | --- |
| RulePolicy | 默认；单测、评测、回归门禁、没有 API key 的时候 | 读结构化会话状态，按规则选 skill、按 recovery.decide 决定重试 / 重规划 / 兜底 |
| OpenAIModel | 配了 LLM_API_KEY，且 AGENT_MODEL=llm | 大模型读系统提示（skill 列表 + 购物状态）和工具结果，自己决定调哪些工具 |

两者走同一个主循环（loop.AgentRuntime）、同一套工具和钩子，评测指标可以直接对比。
RulePolicy 相当于 pi 测试里用的“假模型”，区别是它不是写死的脚本，而是一个完整的规则版导购策略，
它产出的工具调用序列和改造前的 LangGraph 执行图一一对应，所以回归门禁的基线不用重做。
"""

from __future__ import annotations

from typing import Any, Callable

from agent_harness.model import (  # noqa: F401  通用部分在 harness 里，这里转发，保持旧的导入路径
    AssistantMessage, Model, ModelRequest, OpenAIModel, ToolCallRequest,
)

from .catalog import Catalog
from .config import Settings
from .recovery import Action, Situation, decide
from .render import render_reply
from .skills import TaskInput, select_task
from .state_delta import apply_delta, delta_from_parse
from .tools import CATEGORY_SCOPED
from .understanding import TurnParse, rule_parse, split_subrequests

# 软约束的放宽顺序：先放宽属性，再放宽指定品牌。预算、品类、排除品牌属于硬约束，从不放宽
RELAX_ORDER = ("features", "brands_include")
RELAX_LABEL = {"features": "属性要求", "brands_include": "品牌限定"}

Parser = Callable[..., TurnParse | None]


def effective_constraints(s: dict[str, Any], extra_relaxed: tuple[str, ...] = ()) -> dict[str, Any]:
    relaxed = set(s.get("relaxed", [])) | set(extra_relaxed)
    return {k: v for k, v in s.get("constraints", {}).items() if k not in relaxed}


def next_relaxation(s: dict[str, Any]) -> str | None:
    c, relaxed = s.get("constraints", {}), s.get("relaxed", [])
    return next((k for k in RELAX_ORDER if k not in relaxed and c.get(k)), None)


class RulePolicy:
    """规则版导购策略，按 ReAct 的方式工作：每一步看会话状态（上一步的工具结果已经由钩子记进来），决定这一步做什么。

    第一步判断任务类型（skills.select_task），之后每一步根据结果决定加载哪个 skill、调哪些工具。
    找商品的典型过程（每一行是主循环的一步）：

        update_shopping_state + load_skill(product_discovery)
        search_products
        load_skill(product_profiling) + get_product_detail / get_price / get_stock × N   （同一步并发）
        load_skill(product_filtering) + verify_evidence × N
        看结果：有可推荐的 -> load_skill(review_insight) + get_reviews × N
                没有 -> 回到 product_discovery 放宽一个软约束重新检索（或找最接近的）
        load_skill(product_recommendation) + rank_products
        show_products
        最终回复（不带工具调用，主循环结束）

    一句话要了多个品类时触发 Plan：先 todo_write 列出每个品类一项，逐项按上面的过程做，每做完一项更新待办。
    """

    name = "rules"
    deterministic = True

    def __init__(self, catalog: Catalog, settings: Settings, parser: Parser | None = None, ablate: frozenset[str] = frozenset()):
        self.catalog, self.settings, self.parser, self.ablate = catalog, settings, parser, ablate

    async def complete(self, req: ModelRequest) -> AssistantMessage:
        s = req.session
        p = s.get("policy")
        if p is None:  # 每轮开始时主循环把 policy 置空
            p = s["policy"] = {"stage": "start", "pending_notes": []}
        calls: list[tuple[str, dict[str, Any]]] = []
        while not calls:
            stage = p["stage"]
            if stage != "start" and p["pending_notes"]:
                s.setdefault("notes", []).extend(p["pending_notes"])  # 排在工具产生的说明之后
                p["pending_notes"] = []
            if stage == "final":
                return AssistantMessage(text=render_reply(s, self.catalog))
            calls = getattr(self, f"_{stage}")(s, p)
        return AssistantMessage(
            tool_calls=[ToolCallRequest(f"call_{s.get('turn', 0)}_{req.step}_{i}", n, a) for i, (n, a) in enumerate(calls)]
        )

    def _load(self, s: dict, name: str) -> list:
        """要用某个 skill 的工具之前先加载它（已经是当前 skill 就不用）。裸工具消融时不加载。"""
        if "skills" in self.ablate or s.get("skill") == name:
            return []
        return [("load_skill", {"name": name})]  # 同一步里排在它后面的调用，按加载后的 skill 判断白名单

    @staticmethod
    def _profile_calls(pids: list[str]) -> list:
        return [(t, {"product_id": pid}) for pid in pids for t in ("get_product_detail", "get_price", "get_stock")]

    # ---------- 第一步：判断任务 ----------

    def _start(self, s: dict, p: dict) -> list:
        query = s["query"]
        prev = {} if "state" in self.ablate else s.get("constraints", {})
        shown = s.get("shown", [])
        parsed, source = None, "rules"
        if self.parser is not None:
            titles = [self.catalog[i].title for i in shown]
            if getattr(self.parser, "wants_history", False):
                parsed = self.parser(query, prev, titles, history=s.get("messages", []))
            else:
                parsed = self.parser(query, prev, titles)
            source = "llm" if parsed else "rules(llm_failed)"
        if parsed is None:
            parsed = rule_parse(query)
        s["parser"] = source

        if parsed.intent == "search" and not parsed.refs and not parsed.cheaper:
            parts = split_subrequests(query)
            if len(parts) >= 2:
                return self._start_plan(s, p, parts)

        user_delta = delta_from_parse(prev, parsed)
        merged = apply_delta(prev, user_delta).constraints  # 只用来判断品类，真正的合并在工具里做
        refs = list(parsed.refs)
        if parsed.intent == "compare" and not refs and len(shown) >= 2:
            refs = [1, 2]
        focus = [shown[r - 1] for r in refs if 1 <= r <= len(shown)]
        task, reason = select_task(
            TaskInput(parsed.intent, merged.get("category"), tuple(focus), tuple(refs), parsed.cheaper, bool(shown))
        )
        p["task"] = task
        s["refs"], s["clarify_reason"] = refs, reason
        s["intent"] = {"discover": "search", "refine": "search"}.get(task, task)
        calls: list = [("update_shopping_state", {"ops": [o.model_dump() for o in user_delta.ops], "source": "user"})]

        if task == "refine":
            anchor = focus[0] if focus else shown[0]
            snap = {it["id"]: it["price"] for it in s.get("shown_snapshot", {}).get("items", [])}
            price = snap.get(anchor, self.catalog[anchor].price)
            new_max = min(merged.get("budget_max") or price, price - 1)
            calls.append(("update_shopping_state", {
                "ops": [{"op": "set", "field": "budget_max", "value": new_max, "reason": f"锚点 {anchor}"}],
                "source": "relative",
            }))
            p["pending_notes"].append(f"在「{self.catalog[anchor].title}」（{price} 元）的基础上找更便宜的")
            focus = []
        if reason == "unresolved_reference":
            p["pending_notes"].append("没找到你指的是哪个商品")
        s["focus"] = focus
        if task in ("discover", "refine"):
            p["stage"] = "search"
            return calls + self._load(s, "product_discovery")
        if task in ("detail", "compare"):  # 问的是上一轮展示过的商品：直接拉信息
            p["stage"] = "focus_filter"
            return calls + self._load(s, "product_profiling") + self._profile_calls(focus)
        p["stage"] = "final"  # 信息不够：不加载 skill，直接问
        return calls

    # ---------- 计划模式 ----------

    @staticmethod
    def _label(part: TurnParse) -> str:
        bits = [part.category or "商品"]
        if part.budget_max is not None:
            bits.append(f"{part.budget_max} 元以内")
        if part.features:
            bits.append("、".join(part.features))
        return "（".join([bits[0], "，".join(bits[1:]) + "）"]) if len(bits) > 1 else bits[0]

    def _todos(self, p: dict, current: int) -> list[dict]:
        return [
            {"content": f"推荐{label}", "status": "completed" if i < current else "in_progress" if i == current else "pending"}
            for i, label in enumerate(p["labels"])
        ]

    def _start_plan(self, s: dict, p: dict, parts: list[TurnParse]) -> list:
        s["refs"], s["clarify_reason"], s["focus"], s["intent"] = [], None, [], "search"
        p["task"] = "discover"
        p["plan"], p["idx"] = [x.model_dump() for x in parts], 0
        p["labels"] = [self._label(x) for x in parts]
        return [("todo_write", {"items": self._todos(p, 0)})] + self._plan_sub(s, p)

    def _plan_sub(self, s: dict, p: dict) -> list:
        """开始计划里的下一项：清掉上一项的检索状态，写这个品类的约束，直接检索。"""
        s.update(candidates=[], fetched=[], relaxed=[], replan_count=0, tool_errors=[], nearest=None,
                 nearest_candidates=[], decision=None)
        part = TurnParse(**p["plan"][p["idx"]])
        prev = {} if "state" in self.ablate else s.get("constraints", {})
        p["shown_before"] = len(s["shown"]) if s.get("shown_this_turn") else 0
        delta = delta_from_parse(prev, part)
        merged = apply_delta(prev, delta).constraints
        if prev.get("category") and merged.get("category") != prev.get("category"):  # 和工具里的换品类规则一致
            touched = {o.field for o in delta.ops}
            merged = {k: ([] if isinstance(v, list) else None) if k in CATEGORY_SCOPED and k not in touched else v
                      for k, v in merged.items() if not (k == "specs" and k not in touched)}
        p["stage"] = "profile"
        return ([("update_shopping_state", {"ops": [o.model_dump() for o in delta.ops], "source": "user"})]
                + self._load(s, "product_discovery") + [("search_products", {**merged, "limit": self.settings.top_k})])

    def _plan_next(self, s: dict, p: dict) -> list:
        """计划里的一项做完了：记结果，更新待办，开始下一项或者结束。"""
        shown = s["shown"][p["shown_before"]:] if s.get("shown_this_turn") else []
        c = s.get("constraints", {})
        s["plan_results"].append({
            "category": c.get("category"), "shown": shown,
            "reason": None if shown else (s.get("decision") or {}).get("reason", "no_match_under_hard_constraints"),
        })
        s["plan_constraints"][c.get("category")] = effective_constraints(s)
        p["idx"] += 1
        calls: list = [("todo_write", {"items": self._todos(p, p["idx"])})]
        if p["idx"] < len(p["plan"]):
            return calls + self._plan_sub(s, p)
        p["stage"] = "final"
        return calls

    def _done(self, p: dict) -> str:
        """一项商品发现做完以后去哪：计划模式回到计划，否则结束。"""
        return "plan_next" if "plan" in p else "final"

    # ---------- 找商品：每一步看上一步的结果 ----------

    def _search(self, s: dict, p: dict) -> list:
        p["stage"] = "profile"
        relax = (p.pop("relax"),) if "relax" in p else ()
        return self._load(s, "product_discovery") + [("search_products", {**effective_constraints(s, relax), "limit": self.settings.top_k})]

    def _profile(self, s: dict, p: dict) -> list:
        p["stage"] = "filter"
        cands = s.get("candidates", [])
        if not cands:  # 没有候选：直接去决定（放宽 / 最接近 / 兜底）
            p["stage"] = "decide"
            return []
        return self._load(s, "product_profiling") + self._profile_calls(cands)

    def _filter(self, s: dict, p: dict) -> list:
        p["stage"] = "decide"
        if "evidence" in self.ablate:
            return []
        eff = effective_constraints(s)
        fetched = [pid for pid in s.get("candidates", []) if pid in s.get("fetched", [])]
        if not fetched:
            return []
        return self._load(s, "product_filtering") + [("verify_evidence", {"product_id": pid, "constraints": eff}) for pid in fetched]

    def _decide(self, s: dict, p: dict) -> list:
        evidence = s.get("evidence", {})
        usable = [pid for pid in s.get("candidates", []) if evidence.get(pid, {}).get("usable")]
        d = decide(
            Situation(
                task=p.get("task", "discover"),
                usable=len(usable),
                candidates=len(s.get("candidates", [])),
                tool_failures=tuple(e["kind"] for e in s.get("tool_errors", [])),
                next_relaxation=None if "replan" in self.ablate else next_relaxation(s),
                replan_count=s.get("replan_count", 0),
                max_replans=self.settings.max_replans,
            )
        )
        s["decision"] = {"action": d.action.value, "reason": d.reason}
        if d.action is Action.PROCEED:
            p["usable"] = usable
            p["stage"] = "rank"
            return self._load(s, "review_insight") + [("get_reviews", {"product_id": pid}) for pid in usable]
        if d.action is Action.REPLAN:
            p["stage"], p["relax"] = "search", d.detail["relax"]
            return []
        c = s.get("constraints", {})
        if d.reason != "service_unavailable" and c.get("category") and c.get("budget_max") is not None and "plan" not in p:
            # 硬约束下没有商品：找忽略预算后最接近的一个，按实时价报价
            p["stage"] = "nearest_profile"
            args = {k: v for k, v in c.items() if k not in ("budget_max", "features", "brands_include")}
            return self._load(s, "product_discovery") + [("search_products", {**args, "limit": 20, "purpose": "nearest"})]
        p["stage"] = self._done(p)
        return []

    def _rank(self, s: dict, p: dict) -> list:
        p["stage"] = "show"
        return self._load(s, "product_recommendation") + [("rank_products", {"product_ids": p["usable"]})]

    def _show(self, s: dict, p: dict) -> list:
        p["stage"] = self._done(p)
        order = {pid: i for i, pid in enumerate(s.get("ranking", {}))}
        ranked = sorted(p["usable"], key=lambda pid: order.get(pid, len(order)))
        return [("show_products", {"product_ids": ranked[: self.settings.show_k]})]

    def _nearest_profile(self, s: dict, p: dict) -> list:
        found = s.get("nearest_candidates", [])
        if not found:
            p["stage"] = "final"
            return []
        s["nearest"] = min(found, key=lambda pid: self.catalog[pid].price)
        p["stage"] = "nearest_filter"
        return self._load(s, "product_profiling") + self._profile_calls([s["nearest"]])

    def _nearest_filter(self, s: dict, p: dict) -> list:
        p["stage"] = "final"
        if "evidence" in self.ablate or s["nearest"] not in s.get("fetched", []):
            return []
        return self._load(s, "product_filtering") + [("verify_evidence", {"product_id": s["nearest"], "constraints": {}})]

    # ---------- 问某一个 / 对比 ----------

    def _focus_filter(self, s: dict, p: dict) -> list:
        p["stage"] = "focus_reviews"
        fetched = [pid for pid in s["focus"] if pid in s.get("fetched", [])]
        if "evidence" in self.ablate or not fetched:
            return []
        return self._load(s, "product_filtering") + [("verify_evidence", {"product_id": pid, "constraints": {}}) for pid in fetched]

    def _focus_reviews(self, s: dict, p: dict) -> list:
        p["stage"] = "compare" if p.get("task") == "compare" else "final"
        ok = [pid for pid in s["focus"] if pid in s.get("evidence", {})]
        if not ok:
            return []
        return self._load(s, "review_insight") + [("get_reviews", {"product_id": pid}) for pid in ok]

    def _compare(self, s: dict, p: dict) -> list:
        p["stage"] = "final"
        if all(pid in s.get("evidence", {}) for pid in s["focus"]):
            return self._load(s, "product_comparison") + [("compare_products", {"product_ids": s["focus"]})]
        return []
