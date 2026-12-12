"""Tools：模型能调用的全部工具 + 统一的调用网关。

主循环（loop.py，参考 pi / Claude Code）每一步把工具列表交给模型，模型返回要调用的工具，
网关执行后把结果追加进对话。工具分两组（参数和返回值见 docs/tools.md，可用 `python -m shopping_agent.tools` 重新生成）：

**商品工具（9 个原子能力，只读；按 skill 分组，skill 的 allowed-tools 决定当前能调哪些）**

| skill | tool | 下游 | I/O |
| --- | --- | --- | --- |
| Product Discovery | search_products | 搜索服务 | 同步计算 |
| Product Profiling | get_product_detail | 商品详情服务（RPC） | 异步 |
| Product Profiling | get_price | 实时价格服务 | 异步 |
| Product Profiling | get_stock | 库存服务 | 异步 |
| Review Insight | get_reviews | 评论服务 | 异步 |
| Product Filtering | verify_evidence | 价格 / 库存 / 店铺 + 硬约束复核 | 同步计算 |
| Product Filtering | filter_by_attributes | 属性服务 | 同步计算 |
| Product Comparison | compare_products | 详情 + 证据 + 评论 | 同步计算 |
| Product Recommendation | rank_products | 证据 + 评论 + 软偏好 | 同步计算 |

**会话工具（4 个，读写当前会话的结构化状态，串行执行）**

| tool | 作用 |
| --- | --- |
| update_shopping_state | 把这句话带来的约束变化（delta）合并进购物状态 |
| load_skill | 加载一个 skill 的完整说明（SKILL.md），同时把可用工具切换成它声明的那些 |
| todo_write | 写 / 更新这一轮的计划 |
| show_products | 把商品作为推荐展示给用户（Product Recommendation 的最后一步）。按会话约束重新核验，只展示通过的，并写展示快照 |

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
from .profiling import normalize_specs, pros_cons, review_aspects, spec_text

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


# ---------- 商品工具 ----------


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
    specs: dict[str, dict[str, Any]] = Field(
        default_factory=dict, description="数值规格硬约束，单位用 g / cm / 小时，如 {\"重量\": {\"max\": 250, \"unit\": \"g\"}}"
    )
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


async def _rpc(ctx: ToolContext, pid: str):
    if ctx.settings.detail_latency_ms:
        await asyncio.sleep(ctx.settings.detail_latency_ms / 1000)  # 模拟下游 RPC 时延
    if pid not in ctx.catalog:
        raise KeyError(f"product {pid} not found")
    return ctx.catalog[pid]


@tool(
    "get_product_detail",
    "获取商品详情页的静态信息（品牌、商家、评分、属性、规格），规格单位已归一化（重量 g、长度 cm、时长 小时）。"
    "价格和库存是实时数据，用 get_price / get_stock",
    DetailArgs,
    downstream="商品详情服务（PDP）",
    to_content=lambda d: (
        f"{d['title']}（{d['id']}）：{d['brand']}，商家 {d['seller']}，评分 {d['rating']}，销量 {d['sales']}，"
        f"属性 {'、'.join(d['features']) or '无'}，规格 " + "、".join(f"{k} {spec_text(v)}" for k, v in d["specs"].items())
    ),
)
async def get_product_detail(a: DetailArgs, ctx: ToolContext) -> dict[str, Any]:
    p = await _rpc(ctx, a.product_id)
    d = p.model_dump(mode="json", exclude={"price", "detail_price", "stock", "reviews"})
    d["specs"] = normalize_specs(p.specs)
    return d


@tool(
    "get_price",
    "查询商品实时价格（详情页价格）。和列表页价格不一致时会标出来，推荐和预算判断只认这里的价格",
    DetailArgs,
    downstream="实时价格服务",
    to_content=lambda d: f"{d['product_id']}：实时价 {d['price']} 元" + (f"（列表页写 {d['list_price']} 元，不一致）" if d["conflict"] else ""),
)
async def get_price(a: DetailArgs, ctx: ToolContext) -> dict[str, Any]:
    p = await _rpc(ctx, a.product_id)
    price = p.detail_price if p.detail_price is not None else p.price
    return {"product_id": p.id, "price": price, "list_price": p.price, "conflict": price != p.price,
            "updated_at": p.updated_at.isoformat()}


@tool(
    "get_stock",
    "查询商品库存",
    DetailArgs,
    downstream="库存服务",
    to_content=lambda d: f"{d['product_id']}：{'有货（' + str(d['stock']) + ' 件）' if d['in_stock'] else '缺货'}",
)
async def get_stock(a: DetailArgs, ctx: ToolContext) -> dict[str, Any]:
    p = await _rpc(ctx, a.product_id)
    return {"product_id": p.id, "stock": p.stock, "in_stock": p.stock > 0}


class ReviewArgs(BaseModel):
    product_id: str = Field(description="商品 ID")
    limit: int = Field(8, ge=1, le=50, description="最多取多少条评论")


def _review_content(d: dict[str, Any]) -> str:
    def fmt(names):
        return "、".join(f"{a}（{d['aspects'][a]['positive']}/{d['aspects'][a]['mentions']} 好评）" for a in names) or "无"
    sample = "；".join(f"「{q[1]}」" for a in (d["cons"] or d["pros"])[:1] for q in d["aspects"][a]["quotes"][:1])
    return f"{d['product_id']}：{d['count']} 条评论，均分 {d['avg_rating']}；优点 {fmt(d['pros'])}；高频痛点 {fmt(d['cons'])}" + (
        f"；例：{sample}" if sample else "")


@tool(
    "get_reviews",
    "拉取商品评论，并按方面（续航、降噪、尺码……）统计好评 / 差评，给出优点、高频痛点和原文出处",
    ReviewArgs,
    downstream="评论服务",
    to_content=_review_content,
)
async def get_reviews(a: ReviewArgs, ctx: ToolContext) -> dict[str, Any]:
    p = await _rpc(ctx, a.product_id)
    reviews = [r.model_dump(mode="json") for r in sorted(p.reviews, key=lambda r: r.date, reverse=True)[: a.limit]]
    aspects = review_aspects(reviews, p.category)
    pros, cons = pros_cons(aspects)
    avg = round(sum(r["rating"] for r in reviews) / len(reviews), 2) if reviews else None
    return {"product_id": p.id, "count": len(reviews), "avg_rating": avg, "aspects": aspects, "pros": pros, "cons": cons,
            "reviews": [{"id": r["id"], "rating": r["rating"], "text": r["text"]} for r in reviews]}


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
    "把多个商品按同一组维度对齐：实时价、评分、商家、属性、规格（归一化后的单位）、评论里的优点和痛点；给出每个维度谁更好",
    CompareArgs,
    downstream="详情 + 证据",
    to_content=lambda r: "；".join(f"{it['title']} {it['price']} 元 评分 {it['rating']}" for it in r["items"])
    + f"。更便宜：{r['cheapest']}，评分更高：{r['best_rated']}"
    + "".join(f"；{dim}：{v}" for dim, v in r["dimensions"].items()),
)
def compare_products(a: CompareArgs, ctx: ToolContext) -> dict[str, Any]:
    from agent_harness.tools import current_session

    sess = current_session() or {}

    def review_of(pid: str) -> dict[str, Any]:  # 评价维度用 review_insight 的结果；没跑过就留空
        return sess.get("review_insight", {}).get(pid) or {"pros": [], "cons": [], "aspects": {}}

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
                "specs": normalize_specs(p.specs),
                "review": review_of(pid),
            }
        )
    cheapest = min(items, key=lambda x: x["price"])["id"]
    best_rated = max(items, key=lambda x: x["rating"])["id"]
    dims: dict[str, str] = {}
    for key in sorted({k for it in items for k in it["specs"]}):  # 规格按归一化后的值对齐比较
        vals = [(it["title"], it["specs"].get(key)) for it in items]
        if all(v and v["value"] is not None for _, v in vals):
            dims[key] = "，".join(f"{t} {spec_text(v)}" for t, v in vals)
    for it in items:
        rv = it["review"]
        if rv["pros"] or rv["cons"]:
            dims[f"{it['title']} 口碑"] = f"优点 {'、'.join(rv['pros']) or '无'}；痛点 {'、'.join(rv['cons']) or '无'}"
    return {"items": items, "cheapest": cheapest, "best_rated": best_rated, "dimensions": dims}


FEATURE_ASPECT = {"降噪": "降噪", "长续航": "续航", "轻量": "轻量", "缓震": "缓震", "热插拔": "手感"}


class RankArgs(BaseModel):
    product_ids: list[str] = Field(min_length=1, description="通过了硬约束过滤（verify_evidence 可推荐）的商品 ID")
    focus: list[str] = Field(default_factory=list, description="用户在意的点，如“续航”“降噪”“性价比”；不传就用购物状态里的属性要求")


@tool(
    "rank_products",
    "给已通过硬约束的商品排序：评分、评论里用户在意方面的好评率、高频痛点、性价比、软偏好匹配；每个商品给出带数据的推荐理由",
    RankArgs,
    downstream="证据 + 评论 + 软偏好",
    to_content=lambda r: "排序：" + "；".join(f"{x['id']}（{x['score']}：{'，'.join(x['reasons'])}）" for x in r["ranked"])
    + (f"。未参与排序：{r['skipped']}" if r["skipped"] else ""),
)
def rank_products(a: RankArgs, ctx: ToolContext) -> dict[str, Any]:
    s = _session()
    c = s.get("constraints", {})
    focus = a.focus or [FEATURE_ASPECT.get(f, f) for f in c.get("features", [])]
    budget = c.get("budget_max")
    ranked, skipped = [], {}
    for order, pid in enumerate(a.product_ids):
        ev = s.get("evidence", {}).get(pid)
        if ev is None or not ev.get("usable"):  # 排序只在过滤之后做：没核验过、或不满足硬约束的不排
            skipped[pid] = "未通过硬约束核验" if ev else "没有核验结果"
            continue
        p = ctx.catalog[pid]
        # 评价证据来自 review_insight（get_reviews 记在会话里）；没跑过就不算评价分，理由里也不写口碑
        rv = s.get("review_insight", {}).get(pid) or {"pros": [], "cons": [], "aspects": {}}
        score, reasons = (p.rating - 4.0) * 1.0, [f"评分 {p.rating}"]
        cared = [x for x in focus if x in rv["aspects"]]
        if cared:
            rate = sum(rv["aspects"][x] for x in cared) / len(cared)
            score += (rate - 0.5) * 0.8
            reasons.append("评论里" + "、".join(f"{x}好评率 {rv['aspects'][x]:.0%}" for x in cared))
        elif rv["pros"]:
            reasons.append(f"评论常夸{'、'.join(rv['pros'][:2])}")
        if rv["cons"]:
            score -= 0.15 * len(rv["cons"])
            reasons.append(f"注意：评论里{'、'.join(rv['cons'])}差评多")
        if "性价比" in focus or budget:
            ref = budget or max(ctx.catalog[x].price for x in a.product_ids)
            saving = ref - ev["verified_price"]
            score += max(0.0, saving / ref) * 0.3
            if budget and saving >= 0.1 * budget:  # 只差几块钱不算理由
                # 写成百分比：“比预算低 301 元”会被事实校验当成一个没核验过的价格
                reasons.append(f"比预算低 {saving / budget:.0%}")
        matched = [f for f in c.get("features", []) if f in p.features]
        if matched:
            score += 0.2 * len(matched)
            reasons.append(f"有{'、'.join(matched)}")
        ranked.append({"id": pid, "score": round(score, 3), "reasons": reasons, "order": order})
    ranked.sort(key=lambda x: (-x["score"], x["order"]))
    return {"ranked": [{k: v for k, v in x.items() if k != "order"} for x in ranked], "skipped": skipped}


# ---------- 3 个会话工具 ----------


def _session() -> dict[str, Any]:
    return require_session()


CATEGORY_SCOPED = ("budget_min", "budget_max", "brands_include", "brands_exclude", "features", "specs")


class UpdateStateArgs(BaseModel):
    ops: list[dict[str, Any]] = Field(
        default_factory=list,
        description="约束变化，每项 {op: set|unset|add|remove|reset, field, value}；"
        "field 取 category / budget_min / budget_max / brands_include / brands_exclude / features / specs。"
        "specs 是尺寸、重量、续航这类数值硬约束，value 形如 {\"重量\": {\"max\": 250, \"unit\": \"g\"}}（单位用 g / cm / 小时），按规格名合并。"
        "“还是看看索尼的 / 就要索尼”：brands_exclude remove 索尼，同时 brands_include add 索尼；"
        "换品类时只 set category，上一品类的预算、品牌、属性会自动清掉。"
        "features 只写用户要的属性（“降噪”）；“不需要降噪”是不要求，不写进 features（已有就 remove）。"
        "“有没有更便宜的”：budget_max set 成上一轮首推商品的实时价减 1（不是等于），source 用 relative",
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
            if isinstance(constraints[k], dict):
                constraints = {kk: vv for kk, vv in constraints.items() if kk != k}
            else:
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

    cards = [line for i, pid in enumerate(shown, offset + 1)
             for line in card(i, pid, ctx.catalog, s["evidence"][pid], s.get("ranking", {}).get(pid), list(effective.get("specs") or {}))]
    return {"shown": shown, "rejected": rejected, "cards": cards, "route": route, "confidence": conf}


# ---------- 核心工具（harness 提供）：load_skill、todo_write ----------


def _register_core() -> None:
    from .skills import LIBRARY

    register_load_skill(REGISTRY, LIBRARY)
    register_todo(REGISTRY)


_register_core()


def render_markdown() -> str:
    """参数表，docs/tools.md 由它生成。"""
    return REGISTRY.render_markdown()


if __name__ == "__main__":
    print(render_markdown())
