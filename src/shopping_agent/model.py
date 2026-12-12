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
from .skills import SkillInput, select_skill
from .state_delta import apply_delta, delta_from_parse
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
    """规则版导购策略。每一步看会话状态处在哪个阶段，返回这一步要调的工具（或最终回复）。

    一句话要了多个品类时进入计划模式（Plan）：先 todo_write 列出每个品类一项，再逐项跑商品发现，
    每做完一项更新待办，最后按品类分组回复。

    商品发现的典型序列（每一行是主循环的一步）：
        update_shopping_state + load_skill(product_discovery)
        search_products
        get_product_detail × N        （同一步并行）
        verify_evidence × N           （同一步并行）
        show_products                 （或：放宽一个软约束，回到 search_products）
        最终回复（不带工具调用，主循环结束）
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

    # ---------- 阶段 ----------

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
        spec, reason = select_skill(
            SkillInput(parsed.intent, merged.get("category"), tuple(focus), tuple(refs), parsed.cheaper, bool(shown))
        )
        s["refs"], s["clarify_reason"] = refs, reason
        calls: list = [("update_shopping_state", {"ops": [o.model_dump() for o in user_delta.ops], "source": "user"})]

        if spec.name == "budget_refine":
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
        if "skills" in self.ablate:  # 裸工具：没有 load_skill，规则策略自己记下这一轮按哪类任务处理
            s["skill"], s["intent"] = spec.name, spec.intent
        else:
            calls.append(("load_skill", {"name": spec.name}))
        p["stage"] = {
            "product_discovery": "search", "budget_refine": "search",
            "product_compare": "focus_detail", "product_detail": "focus_detail",
        }.get(spec.name, "final")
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
        s["refs"], s["clarify_reason"], s["focus"] = [], None, []
        p["plan"], p["idx"] = [x.model_dump() for x in parts], 0
        p["labels"] = [self._label(x) for x in parts]
        calls: list = [("todo_write", {"items": self._todos(p, 0)})]
        if "skills" in self.ablate:
            s["skill"], s["intent"] = "product_discovery", "search"
        else:
            calls.append(("load_skill", {"name": "product_discovery"}))
        p["stage"] = "plan_sub"
        return calls

    def _plan_sub(self, s: dict, p: dict) -> list:
        """开始计划里的下一项：清掉上一项的检索状态，写这个品类的约束。"""
        s.update(candidates=[], fetched=[], relaxed=[], replan_count=0, tool_errors=[], nearest=None,
                 nearest_candidates=[], decision=None)
        part = TurnParse(**p["plan"][p["idx"]])
        prev = {} if "state" in self.ablate else s.get("constraints", {})
        p["shown_before"] = len(s["shown"]) if s.get("shown_this_turn") else 0
        p["stage"] = "search"
        ops = [o.model_dump() for o in delta_from_parse(prev, part).ops]
        return [("update_shopping_state", {"ops": ops, "source": "user"})]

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
        """商品发现做完以后去哪：计划模式回到计划，否则结束。"""
        return "plan_next" if "plan" in p else "final"

    # ---------- 商品发现 ----------

    def _search(self, s: dict, p: dict) -> list:
        p["stage"] = "details"
        relax = (p.pop("relax"),) if "relax" in p else ()
        return [("search_products", {**effective_constraints(s, relax), "limit": self.settings.top_k})]

    def _details(self, s: dict, p: dict) -> list:
        p["stage"] = "verify"
        return [("get_product_detail", {"product_id": pid}) for pid in s.get("candidates", [])]

    def _verify(self, s: dict, p: dict) -> list:
        p["stage"] = "decide"
        if "evidence" in self.ablate:
            return []
        eff = effective_constraints(s)
        return [("verify_evidence", {"product_id": pid, "constraints": eff}) for pid in s.get("candidates", []) if pid in s.get("fetched", [])]

    def _decide(self, s: dict, p: dict) -> list:
        evidence = s.get("evidence", {})
        usable = [pid for pid in s.get("candidates", []) if evidence.get(pid, {}).get("usable")]
        d = decide(
            Situation(
                skill=s.get("skill") or "product_discovery",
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
            p["stage"] = self._done(p)
            return [("show_products", {"product_ids": usable[: self.settings.show_k]})]
        if d.action is Action.REPLAN:
            p["stage"], p["relax"] = "search", d.detail["relax"]
            return []
        c = s.get("constraints", {})
        if d.reason != "service_unavailable" and c.get("category") and c.get("budget_max") is not None and "plan" not in p:
            # 硬约束下没有商品：找忽略预算后最接近的一个，按详情价报价
            p["stage"] = "nearest_detail"
            args = {k: v for k, v in c.items() if k not in ("budget_max", "features", "brands_include")}
            return [("search_products", {**args, "limit": 20, "purpose": "nearest"})]
        p["stage"] = self._done(p)
        return []

    def _nearest_detail(self, s: dict, p: dict) -> list:
        found = s.get("nearest_candidates", [])
        if not found:
            p["stage"] = "final"
            return []
        s["nearest"] = min(found, key=lambda pid: self.catalog[pid].price)
        p["stage"] = "nearest_verify"
        return [("get_product_detail", {"product_id": s["nearest"]})]

    def _nearest_verify(self, s: dict, p: dict) -> list:
        p["stage"] = "final"
        if "evidence" in self.ablate or s["nearest"] not in s.get("fetched", []):
            return []
        return [("verify_evidence", {"product_id": s["nearest"], "constraints": {}})]

    def _focus_detail(self, s: dict, p: dict) -> list:
        p["stage"] = "focus_verify"
        return [("get_product_detail", {"product_id": pid}) for pid in s["focus"]]

    def _focus_verify(self, s: dict, p: dict) -> list:
        p["stage"] = "compare" if s.get("skill") == "product_compare" else "final"
        if "evidence" in self.ablate:
            return []
        return [("verify_evidence", {"product_id": pid, "constraints": {}}) for pid in s["focus"] if pid in s.get("fetched", [])]

    def _compare(self, s: dict, p: dict) -> list:
        p["stage"] = "final"
        if all(pid in s.get("evidence", {}) for pid in s["focus"]):
            return [("compare_products", {"product_ids": s["focus"]})]
        return []
