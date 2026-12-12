"""Tools：模型能调用的全部工具 + 统一的调用网关。

主循环（loop.py，参考 pi / Claude Code）每一步把工具列表交给模型，模型返回要调用的工具，
网关执行后把结果追加进对话。工具分两组（参数和返回值见 docs/tools.md，可用 `python -m shopping_agent.tools` 重新生成）：

**Product Discovery（5 个，对应下游服务，都是只读的）**

| tool | 下游 | I/O |
| --- | --- | --- |
| search_products | 搜索服务 | 同步计算 |
| filter_by_attributes | 属性服务 | 同步计算 |
| get_product_detail | 商品详情服务（RPC） | 异步 |
| verify_evidence | 价格 / 库存 / 店铺服务 | 同步计算 |
| compare_products | 详情 + 证据 | 同步计算 |

**会话工具（3 个，读写当前会话的结构化状态，串行执行）**

| tool | 作用 |
| --- | --- |
| update_shopping_state | 把这句话带来的约束变化（delta）合并进购物状态 |
| load_skill | 加载一个 skill 的完整说明（SKILL.md），同时把可用工具切换成它声明的那些 |
| show_products | 把商品作为推荐展示给用户。按会话约束重新核验，只展示通过的，并写展示快照 |

“只推荐核验过的商品”靠 show_products 保证，不靠模型自觉：模型传什么 ID 都会被重新核验。

所有调用都经过 acall_tool()（异步）或 call_tool()（同步包装），顺序参考 pi-agent-core 的 tool 执行流程：

1. **参数**：pydantic 校验，失败直接返回 invalid_args，不调下游，也不重试；
2. **before_tool_call 钩子**：任何一个钩子返回拒绝原因就不执行（error_kind=forbidden）。
   “当前 skill 没声明的 tool 不能调”就是一个内置钩子（skill_allowlist_hook）；
3. **超时**：异步 tool 用 asyncio.wait_for，超时会真正取消协程。
   以前用线程池 + future.result(timeout)，超时只是不等了，线程还在跑，
   线程池被慢请求占满后连健康的 tool 都会超时（docs/bad_cases.md 的 Bad Case 2）；
4. **重试**：只有 timeout / unavailable、只有只读 tool 才重试，指数退避 + 抖动（recovery.should_retry）；
5. **after_tool_call 钩子**：可以改写结果（比如字段脱敏、补充信息）；
6. **返回**：{"ok", "data" | "error", "error_kind", "content", "latency_ms", "attempts", "event"}，失败不抛异常，
   交给编排层（recovery.decide）决定重规划、追问还是兜底。
   和 pi 一样分两份：`data` 是给代码用的结构化结果，`content` 是给模型看的简短文本；
7. **观测**：每次调用生成一个 span，parent 是主循环当前这一步的 span；trace_id、轮次、步骤、skill 从 contextvars 读；
   同时推 tool_execution_start / tool_execution_end 事件（tracing.emit）。
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field

from agent_harness.skills import register_load_skill
from agent_harness.todo import register_todo
from agent_harness.tools import (  # noqa: F401  网关是所有领域共用的，这里转发，保持旧的导入路径
    Tool, ToolCall, ToolHooks, ToolRegistry, ToolUnavailable, acall_tool, call_tool, gather_limited,
    require_session, skill_allowlist_hook,
)

from . import retrieval
from .catalog import Catalog
from .config import Settings
from .evidence import build_evidence, hard_violations

# 购物 Agent 自己的工具注册表（通用 harness 里每个领域 Agent 各有一个）
REGISTRY = ToolRegistry()
TOOLS: dict[str, Tool] = REGISTRY.tools
tool = REGISTRY.tool


@dataclass
class ToolContext:
    """购物工具的上下文：网关要的 settings / registry / hooks，加上购物自己的商品库。"""

    catalog: Catalog
    settings: Settings
    hooks: ToolHooks = field(default_factory=ToolHooks)
    env: dict[str, Any] = field(default_factory=dict)  # 会话工具要用的服务：store、memory、ablate
    registry: ToolRegistry = field(default_factory=lambda: REGISTRY)


# ---------- 5 个 Product Discovery tool ----------


class SearchArgs(BaseModel):
    category: str = Field(description="品类，如“蓝牙耳机”")
    purpose: Literal["candidates", "nearest"] = Field(
        "candidates", description="candidates：找推荐候选；nearest：条件下没有商品时，找忽略预算后最接近的一个"
    )
    budget_min: int | None = Field(None, ge=0, description="预算下限（元）")
    budget_max: int | None = Field(None, ge=0, description="预算上限（元），按列表价粗筛")
    brands_include: list[str] = Field(default_factory=list, description="只看这些品牌")
    brands_exclude: list[str] = Field(default_factory=list, description="不看这些品牌")
    features: list[str] = Field(default_factory=list, description="必须具备的属性，如“降噪”")
    limit: int = Field(5, ge=1, le=20, description="返回的候选数")


@tool(
    "search_products",
    "按品类、预算、品牌和属性检索商品，返回按相关度排序的商品 ID",
    SearchArgs,
    downstream="商品搜索服务",
    to_content=lambda ids: f"找到 {len(ids)} 个候选：{'、'.join(ids)}" if ids else "没有符合条件的候选",
)
def search_products(a: SearchArgs, ctx: ToolContext) -> list[str]:
    from .understanding import CATEGORIES, normalize_category

    category = normalize_category(a.category)
    if category is None:  # 不认识的品类：报错并给出可选值，让模型自己改，而不是静默返回空
        raise LookupError(f"未知品类「{a.category}」，可选：{'、'.join(CATEGORIES)}")
    return retrieval.search(ctx.catalog, {**a.model_dump(exclude={"limit", "purpose"}), "category": category}, a.limit)


class FilterArgs(BaseModel):
    product_ids: list[str] = Field(description="待筛选的商品 ID")
    features: list[str] = Field(description="必须同时具备的属性")


@tool("filter_by_attributes", "在给定商品中筛出具备全部指定属性的商品", FilterArgs, downstream="SKU / 属性服务")
def filter_by_attributes(a: FilterArgs, ctx: ToolContext) -> list[str]:
    return [pid for pid in a.product_ids if pid in ctx.catalog and all(f in ctx.catalog[pid].features for f in a.features)]


class DetailArgs(BaseModel):
    product_id: str = Field(description="商品 ID")


@tool(
    "get_product_detail",
    "获取商品详情页信息（价格、库存、商家、属性、更新时间）",
    DetailArgs,
    downstream="商品详情服务（PDP）",
    to_content=lambda d: (
        f"{d['title']}（{d['id']}）：详情价 {d['detail_price'] if d['detail_price'] is not None else d['price']} 元，"
        f"{'有货' if d['stock'] > 0 else '缺货'}，评分 {d['rating']}，商家 {d['seller']}"
    ),
)
async def get_product_detail(a: DetailArgs, ctx: ToolContext) -> dict[str, Any]:
    if ctx.settings.detail_latency_ms:
        await asyncio.sleep(ctx.settings.detail_latency_ms / 1000)  # 模拟详情服务的 RPC 时延
    if a.product_id not in ctx.catalog:
        raise KeyError(f"product {a.product_id} not found")
    return ctx.catalog[a.product_id].model_dump(mode="json")


class VerifyArgs(BaseModel):
    product_id: str = Field(description="商品 ID")
    constraints: dict[str, Any] = Field(default_factory=dict, description="要复核的硬约束（品类、预算、品牌）")


@tool(
    "verify_evidence",
    "聚合并校验商品证据（详情价、库存、商家评分、时效），复核硬约束，给出置信度",
    VerifyArgs,
    downstream="价格 / 库存 / 店铺服务",
    to_content=lambda ev: (
        f"{ev['product_id']}：{'可推荐' if ev['usable'] else '不可推荐（' + '、'.join(ev['violations']) + '）'}，"
        f"核验价 {ev['verified_price']} 元，置信度 {ev['confidence']}"
        + (f"，问题：{'、'.join(ev['issues'])}" if ev["issues"] else "")
    ),
)
def verify_evidence(a: VerifyArgs, ctx: ToolContext) -> dict[str, Any]:
    p = ctx.catalog[a.product_id]
    ev = build_evidence(p, ctx.settings)
    ev["violations"] = hard_violations(p, ev, a.constraints)
    ev["usable"] = not ev["violations"]
    return ev


class CompareArgs(BaseModel):
    product_ids: list[str] = Field(min_length=2, description="要对比的商品 ID")


@tool(
    "compare_products",
    "按详情价对比多个商品的价格、评分、商家和属性",
    CompareArgs,
    downstream="详情 + 证据",
    to_content=lambda r: "；".join(f"{it['title']} {it['price']} 元 评分 {it['rating']}" for it in r["items"])
    + f"。更便宜：{r['cheapest']}，评分更高：{r['best_rated']}",
)
def compare_products(a: CompareArgs, ctx: ToolContext) -> dict[str, Any]:
    items = []
    for pid in a.product_ids:
        p = ctx.catalog[pid]
        ev = build_evidence(p, ctx.settings)
        items.append(
            {
                "id": pid,
                "title": p.title,
                "price": ev["verified_price"],
                "rating": p.rating,
                "seller_rating": p.seller_rating,
                "features": p.features,
                "in_stock": ev["in_stock"],
                "issues": ev["issues"],
            }
        )
    cheapest = min(items, key=lambda x: x["price"])["id"]
    best_rated = max(items, key=lambda x: x["rating"])["id"]
    return {"items": items, "cheapest": cheapest, "best_rated": best_rated}


# ---------- 3 个会话工具 ----------


def _session() -> dict[str, Any]:
    return require_session()


CATEGORY_SCOPED = ("budget_min", "budget_max", "brands_include", "brands_exclude", "features")


class UpdateStateArgs(BaseModel):
    ops: list[dict[str, Any]] = Field(
        default_factory=list,
        description="约束变化，每项 {op: set|unset|add|remove|reset, field, value}；"
        "field 取 category / budget_min / budget_max / brands_include / brands_exclude / features。"
        "“还是看看索尼的 / 就要索尼”：brands_exclude remove 索尼，同时 brands_include add 索尼；"
        "换品类时只 set category，上一品类的预算、品牌、属性会自动清掉",
    )
    source: Literal["user", "relative"] = Field(
        "user", description="user：用户这句话说的；relative：由“更便宜的”这类相对说法推出来的（不进长期记忆）"
    )


@tool(
    "update_shopping_state",
    "把用户这句话带来的约束变化合并进购物状态。只描述变化，不要把旧约束抄一遍；冲突以新为准",
    UpdateStateArgs,
    downstream="会话状态",
    group="session",
    execution_mode="sequential",
    to_content=lambda r: f"当前约束：{json.dumps(r['constraints'], ensure_ascii=False)}"
    + (f"；说明：{'；'.join(r['notes'])}" if r["notes"] else ""),
)
def update_shopping_state(a: UpdateStateArgs, ctx: ToolContext) -> dict[str, Any]:
    from .state_delta import DeltaOp, StateDelta, apply_delta
    from .understanding import CATEGORIES, diff_constraints, normalize_category

    for o in a.ops:  # 品类规范成商品库里的标准名；认不出来就整次更新作废，让模型改
        if o.get("field") == "category" and o.get("op") == "set":
            canon = normalize_category(o.get("value"))
            if canon is None:
                raise LookupError(f"未知品类「{o.get('value')}」，可选：{'、'.join(CATEGORIES)}")
            o["value"] = canon
    s = _session()
    # 消融“结构化状态”：不继承跨轮约束，每轮只看这一句话
    prev = {} if "state" in ctx.env.get("ablate", ()) else s.get("constraints", {})
    delta = StateDelta(source=a.source, ops=[DeltaOp(**o) for o in a.ops])
    merged = apply_delta(prev, delta)
    constraints, notes = merged.constraints, list(merged.conflicts)
    if prev.get("category") and constraints.get("category") and constraints["category"] != prev["category"]:
        # 约束是按品类说的（“耳机不要小米”不代表手机也不要小米）。这条写在代码里，不靠模型记得去 reset：
        # 第一次大模型评测里，“换个话题，看看跑鞋”之后排除小米还留着
        touched = {o.field for o in delta.ops}
        dropped = [k for k in CATEGORY_SCOPED if k in constraints and k not in touched and constraints[k] not in (None, [])]
        for k in dropped:
            constraints = {**constraints, k: [] if isinstance(constraints[k], list) else None}
        if dropped:
            notes.append(f"换成{constraints['category']}，上一个品类的 {'、'.join(dropped)} 不再沿用")
    s.setdefault("deltas", []).append({"source": a.source, "ops": [o.short() for o in delta.ops]})
    if a.source == "user":
        # 只记录用户这句话带来的变化；画像预填、“更便宜的”不算用户原话，不进长期记忆
        s["constraint_diff"] = diff_constraints(prev, constraints)
        # 新会话第一次出现品类：用长期画像预填（来源记为 profile）
        if "memory" not in ctx.env.get("ablate", ()) and not prev.get("category") and constraints.get("category"):
            constraints, profile_notes = _prefill_from_profile(s, constraints, ctx)
            notes += profile_notes
    s["constraints"] = constraints
    s.setdefault("notes", []).extend(notes)
    return {"constraints": constraints, "conflicts": merged.conflicts, "notes": notes}


def _prefill_from_profile(s: dict[str, Any], constraints: dict[str, Any], ctx: ToolContext) -> tuple[dict, list[str]]:
    from .archive import Caller
    from .memory import load_profile
    from .state_delta import DeltaOp, StateDelta, apply_delta

    store, memory = ctx.env.get("store"), ctx.env.get("memory")
    if store is None:
        return constraints, []
    caller = Caller(user_id=s["user_id"], thread_id=s.get("thread_id", "default"))
    if memory is not None:
        s["memory_hits"] = [h["id"] for h in memory.search(caller, s.get("query", ""), k=3)]
    profile = load_profile(store, s["user_id"])
    dislikes = [
        b
        for b in profile.get("brand_dislikes", {}).get(constraints["category"], [])
        if b not in constraints["brands_include"] and b not in constraints["brands_exclude"]
    ]
    if not dislikes:
        return constraints, []
    d = StateDelta(source="profile", ops=[DeltaOp(op="add", field="brands_exclude", value=dislikes)])
    s["deltas"].append({"source": "profile", "ops": [o.short() for o in d.ops]})
    return apply_delta(constraints, d).constraints, [f"沿用你之前的偏好：不看{'、'.join(dislikes)}"]


def _on_skill_loaded(state: dict[str, Any], skill: Any) -> None:
    from .skills import SKILLS

    state["intent"] = SKILLS[skill.name].intent


class ShowArgs(BaseModel):
    product_ids: list[str] = Field(min_length=1, description="要推荐给用户的商品 ID，按推荐顺序")


@tool(
    "show_products",
    "把商品作为推荐展示给用户。会按当前约束重新核验，只展示通过的商品，价格用详情价",
    ShowArgs,
    downstream="证据层",
    group="session",
    execution_mode="sequential",
    to_content=lambda r: ("\n".join(r["cards"]) if r["shown"] else "没有可以展示的商品")
    + (f"\n未展示：{r['rejected']}" if r["rejected"] else "")
    + ("\n提示：show_products 只展示当前品类的商品。一句话要多个品类时，每个品类先 update_shopping_state 切过去，"
       "再检索、展示（同一轮里会接着编号）" if any("category" in str(v) for v in r["rejected"].values()) else ""),
)
def show_products(a: ShowArgs, ctx: ToolContext) -> dict[str, Any]:
    from statistics import mean

    s = _session()
    relaxed = set(s.get("relaxed", []))
    effective = {k: v for k, v in s.get("constraints", {}).items() if k not in relaxed}
    shown, rejected = [], {}
    for pid in a.product_ids:  # 先核验再截取：模型多给了候选时，取前 show_k 个合格的
        if len(shown) >= ctx.settings.show_k:
            break
        if pid not in ctx.catalog:
            rejected[pid] = ["not_found"]
            continue
        if "evidence" in ctx.env.get("ablate", ()):
            ev = s.get("evidence", {}).get(pid)  # 消融：相信之前拿到的列表价
            if ev is None:
                rejected[pid] = ["no_evidence"]
                continue
        else:
            p = ctx.catalog[pid]
            ev = build_evidence(p, ctx.settings)
            ev["violations"] = hard_violations(p, ev, effective)
            ev["usable"] = not ev["violations"]
        if not ev["usable"]:
            rejected[pid] = ev["violations"]
            continue
        s.setdefault("evidence", {})[pid] = ev
        shown.append(pid)
    if not shown:
        return {"shown": [], "rejected": rejected, "cards": [], "route": None}
    s.setdefault("plan_constraints", {})[effective.get("category")] = effective  # 每个品类按展示时的约束判
    # 同一轮里多次展示（计划里每个品类各展示一次）就累加，序号接着往下排，“第四个”能指到第二个品类的商品
    before = s["shown"] if s.get("shown_this_turn") else []
    offset = len(before)
    all_shown = before + [p for p in shown if p not in before]
    conf = round(mean(s["evidence"][p]["confidence"] for p in all_shown), 2)
    route = "recommend" if conf >= ctx.settings.min_confidence else "caveat"
    s["shown"], s["confidence"], s["route_hint"], s["shown_this_turn"] = all_shown, conf, route, True
    s["shown_snapshot"] = {
        "version": s.get("turn", 0),
        "items": [
            {"ord": i, "id": pid, "title": ctx.catalog[pid].title, "price": s["evidence"][pid]["verified_price"]}
            for i, pid in enumerate(all_shown, 1)
        ],
    }
    from .render import card

    cards = [line for i, pid in enumerate(shown, offset + 1) for line in card(i, pid, ctx.catalog, s["evidence"][pid])]
    return {"shown": shown, "rejected": rejected, "cards": cards, "route": route, "confidence": conf}


# ---------- 核心工具（harness 提供）：load_skill、todo_write ----------


def _register_core() -> None:
    from .skills import LIBRARY

    register_load_skill(REGISTRY, LIBRARY, on_load=_on_skill_loaded)
    register_todo(REGISTRY)


_register_core()


def render_markdown() -> str:
    """参数表，docs/tools.md 由它生成。"""
    return REGISTRY.render_markdown()


if __name__ == "__main__":
    print(render_markdown())
