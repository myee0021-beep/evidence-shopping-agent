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

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from .catalog import Catalog
from .config import Settings
from .recovery import Action, Situation, decide
from .render import render_reply
from .skills import SkillInput, select_skill
from .state_delta import apply_delta, delta_from_parse
from .understanding import TurnParse, rule_parse

# 软约束的放宽顺序：先放宽属性，再放宽指定品牌。预算、品类、排除品牌属于硬约束，从不放宽
RELAX_ORDER = ("features", "brands_include")
RELAX_LABEL = {"features": "属性要求", "brands_include": "品牌限定"}

Parser = Callable[..., TurnParse | None]


@dataclass
class ToolCallRequest:
    id: str
    name: str
    args: dict[str, Any]


@dataclass
class AssistantMessage:
    text: str = ""
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)

    def to_message(self) -> dict[str, Any]:
        m: dict[str, Any] = {"role": "assistant", "content": self.text}
        if self.tool_calls:
            m["tool_calls"] = [
                {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": json.dumps(c.args, ensure_ascii=False)}}
                for c in self.tool_calls
            ]
        return m


@dataclass
class ModelRequest:
    system: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    session: dict[str, Any]  # 规则策略直接读结构化状态；大模型只看 system 和 messages
    step: int


class Model(Protocol):
    name: str

    async def complete(self, req: ModelRequest) -> AssistantMessage: ...


def effective_constraints(s: dict[str, Any], extra_relaxed: tuple[str, ...] = ()) -> dict[str, Any]:
    relaxed = set(s.get("relaxed", [])) | set(extra_relaxed)
    return {k: v for k, v in s.get("constraints", {}).items() if k not in relaxed}


def next_relaxation(s: dict[str, Any]) -> str | None:
    c, relaxed = s.get("constraints", {}), s.get("relaxed", [])
    return next((k for k in RELAX_ORDER if k not in relaxed and c.get(k)), None)


class RulePolicy:
    """规则版导购策略。每一步看会话状态处在哪个阶段，返回这一步要调的工具（或最终回复）。

    商品发现的典型序列（每一行是主循环的一步）：
        update_shopping_state + load_skill(product_discovery)
        search_products
        get_product_detail × N        （同一步并行）
        verify_evidence × N           （同一步并行）
        show_products                 （或：放宽一个软约束，回到 search_products）
        最终回复（不带工具调用，主循环结束）
    """

    name = "rules"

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
        calls.append(("load_skill", {"name": spec.name}))
        p["stage"] = {
            "product_discovery": "search", "budget_refine": "search",
            "product_compare": "focus_detail", "product_detail": "focus_detail",
        }.get(spec.name, "final")
        return calls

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
            p["stage"] = "final"
            return [("show_products", {"product_ids": usable[: self.settings.show_k]})]
        if d.action is Action.REPLAN:
            p["stage"], p["relax"] = "search", d.detail["relax"]
            return []
        c = s.get("constraints", {})
        if d.reason != "service_unavailable" and c.get("category") and c.get("budget_max") is not None:
            # 硬约束下没有商品：找忽略预算后最接近的一个，按详情价报价
            p["stage"] = "nearest_detail"
            args = {k: v for k, v in c.items() if k not in ("budget_max", "features", "brands_include")}
            return [("search_products", {**args, "limit": 20, "purpose": "nearest"})]
        p["stage"] = "final"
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


class OpenAIModel:
    """OpenAI 兼容接口的大模型（Qwen、DeepSeek 等），原生 function calling。"""

    # 不让服务端用 brotli 压缩响应：openai 3.x 底层的 httpx2 按新版 brotli 的接口解压
    # （process(..., output_buffer_limit=...)），环境里装的是旧版 brotli（比如 conda base 自带的 1.1.0）时，
    # 每次调用都会报 TypeError: process() takes no keyword arguments。gzip 足够，响应体也不大。
    DEFAULT_HEADERS = {"Accept-Encoding": "gzip, deflate"}

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str = "qwen-plus",
        client: Any = None,
        http_client: Any = None,
    ):
        # 传了 client / http_client 就一直用它；否则按事件循环创建（见 _client_for_loop）
        self._fixed = client
        self._http_client = http_client
        self._api_key, self._base_url = api_key, base_url
        self._client: Any = None
        self._client_loop: Any = None
        self.model = model
        self.name = f"openai:{model}"

    def _client_for_loop(self) -> Any:
        """每个事件循环一个客户端。

        同步入口 agent.invoke() 每轮用 asyncio.run 开一个新循环、跑完关掉。客户端的连接池里留着的连接
        属于上一个已经关掉的循环，下一轮复用就报 RuntimeError: Event loop is closed（实际遇到过，
        评测里时好时坏）。HTTP 服务走 ainvoke，一直在同一个循环里，连接照常复用。
        """
        if self._fixed is not None:
            return self._fixed
        loop = asyncio.get_running_loop()
        if self._client is None or self._client_loop is not loop:
            from openai import AsyncOpenAI  # 可选依赖

            kw = {"http_client": self._http_client} if self._http_client is not None else {}
            self._client = AsyncOpenAI(
                api_key=self._api_key, base_url=self._base_url, default_headers=self.DEFAULT_HEADERS, **kw
            )
            self._client_loop = loop
        return self._client

    async def complete(self, req: ModelRequest) -> AssistantMessage:
        messages = [{"role": "system", "content": req.system}] + [_to_api(m) for m in req.messages]
        resp = await self._client_for_loop().chat.completions.create(
            model=self.model, messages=messages, tools=req.tools, temperature=0
        )
        msg = resp.choices[0].message
        calls = []
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
                if not isinstance(args, dict):
                    raise ValueError("arguments must be an object")
            except (json.JSONDecodeError, ValueError):
                args = {"__invalid_json__": tc.function.arguments}  # 网关会返回 invalid_args，模型下一步能看到
            calls.append(ToolCallRequest(tc.id, tc.function.name, args))
        usage = getattr(resp, "usage", None)
        return AssistantMessage(
            text=msg.content or "",
            tool_calls=calls,
            usage={"prompt_tokens": getattr(usage, "prompt_tokens", 0), "completion_tokens": getattr(usage, "completion_tokens", 0)} if usage else {},
        )


def _to_api(m: dict[str, Any]) -> dict[str, Any]:
    """会话里的消息 -> OpenAI 格式：去掉内部字段。"""
    keep = {"role", "content", "tool_calls", "tool_call_id", "name"}
    out = {k: v for k, v in m.items() if k in keep}
    if out.get("role") == "tool":
        out.pop("name", None)
    return out
