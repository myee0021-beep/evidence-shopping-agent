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
import inspect
import json
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Literal

from pydantic import BaseModel, Field, ValidationError

from . import retrieval, tracing
from .catalog import Catalog
from .config import Settings
from .evidence import build_evidence, hard_violations
from .recovery import ToolErrorKind, backoff_ms, should_retry


class ToolUnavailable(Exception):
    """下游暂时不可用（连接失败、限流、5xx）。可以重试。"""


@dataclass(frozen=True)
class ToolCall:
    """传给钩子的一次调用。"""

    name: str
    args: dict[str, Any]
    skill: str | None
    node: str
    idempotent: bool


# PreToolUse（参考 Claude Code / pi 的 beforeToolCall）：
#   返回 None 放行；返回 str 或 {"block": 原因} 拒绝；返回 {"args": 新参数} 改写参数后再校验一次。
# 可以是普通函数或协程函数
BeforeHook = Callable[[ToolCall], "str | dict | None | Awaitable[str | dict | None]"]
# PostToolUse：返回一个 dict 就用它更新结果（比如替换 data / content）；返回 None 不改
AfterHook = Callable[[ToolCall, dict], "dict | None | Awaitable[dict | None]"]


def skill_allowlist_hook(call: ToolCall) -> str | None:
    """内置钩子：当前 skill 没声明的 tool 不能调。白名单由主循环每一步放进 contextvars。"""
    allowed = tracing.allowed_tools_var.get()
    if allowed is not None and call.name not in allowed:
        return f"tool {call.name} is not declared by skill {call.skill}"
    return None


@dataclass
class ToolHooks:
    before: list[BeforeHook] = field(default_factory=lambda: [skill_allowlist_hook])
    after: list[AfterHook] = field(default_factory=list)


@dataclass
class ToolContext:
    catalog: Catalog
    settings: Settings
    hooks: ToolHooks = field(default_factory=ToolHooks)
    env: dict[str, Any] = field(default_factory=dict)  # 会话工具要用的服务：store、memory、ablate


@dataclass
class Tool:
    name: str
    description: str
    args_model: type[BaseModel]
    fn: Callable[[Any, ToolContext], Any]
    idempotent: bool = True  # 只读 tool 可以安全重试；加购、下单这类写操作不能
    downstream: str = ""
    # 同步函数里有阻塞 I/O（比如老的同步 SDK）时设为 True，放到线程里跑。
    # 注意：线程里的调用超时后无法取消，只是不再等它，所以下游客户端优先用异步的。
    blocking: bool = False
    # 一批调用里只要有一个 tool 是 sequential，整批就串行（参考 pi 的 executionMode）。
    # 加购、下单这类有先后依赖或副作用的 tool 用 sequential
    execution_mode: Literal["parallel", "sequential"] = "parallel"
    to_content: Callable[[Any], str] | None = None  # data -> 给模型看的文本；不设就用截断的 JSON
    group: str = "product_discovery"  # product_discovery | session

    @property
    def is_async(self) -> bool:
        return inspect.iscoroutinefunction(self.fn)

    def schema(self) -> dict[str, Any]:
        """导出成 OpenAI 兼容的 function calling 格式。"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.args_model.model_json_schema(),
            },
        }


TOOLS: dict[str, Tool] = {}


def tool(name: str, description: str, args_model: type[BaseModel], downstream: str = "", **kw: Any):
    def deco(fn):
        TOOLS[name] = Tool(name, description, args_model, fn, downstream=downstream, **kw)
        return fn

    return deco


def _classify(e: BaseException) -> ToolErrorKind:
    if isinstance(e, (asyncio.TimeoutError, TimeoutError)):
        return ToolErrorKind.TIMEOUT
    if isinstance(e, (ConnectionError, ToolUnavailable)):
        return ToolErrorKind.UNAVAILABLE
    if isinstance(e, LookupError):  # KeyError / IndexError：要的东西不存在
        return ToolErrorKind.NOT_FOUND
    return ToolErrorKind.INTERNAL


async def _invoke_once(t: Tool, args: BaseModel, ctx: ToolContext, timeout: float) -> Any:
    if t.is_async:
        return await asyncio.wait_for(t.fn(args, ctx), timeout)
    if t.blocking:
        return await asyncio.wait_for(asyncio.to_thread(t.fn, args, ctx), timeout)
    return t.fn(args, ctx)  # 纯计算、微秒级，直接调用


async def _maybe_await(x: Any) -> Any:
    return await x if inspect.isawaitable(x) else x


def _default_content(data: Any, limit: int = 400) -> str:
    text = json.dumps(data, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[: limit - 3] + "..."


async def acall_tool(name: str, args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    start = time.perf_counter()
    s = ctx.settings
    attempts = 0
    result: dict[str, Any]
    parent = tracing.span_var.get()
    span = tracing.new_span_id()
    token = tracing.span_var.set(span)  # 只影响当前 Task；并行的兄弟调用各有各的 span
    try:
        await tracing.emit("tool_execution_start", tool=name, args=args, span=span, parent_span=parent)
        t = TOOLS.get(name)
        parsed = None
        if t is None:
            result = {"ok": False, "error": f"unknown tool: {name}", "error_kind": ToolErrorKind.UNKNOWN_TOOL}
        else:
            try:
                parsed = t.args_model(**args)
            except ValidationError as e:  # 参数错误重试也没用，直接返回
                result = {
                    "ok": False,
                    "error": f"invalid args: {e.errors()[0]['msg']}",
                    "error_kind": ToolErrorKind.INVALID_ARGS,
                }
        call = ToolCall(name, args, tracing.skill_var.get(), tracing.node_var.get(), t.idempotent if t else True)
        if parsed is not None:
            for hook in ctx.hooks.before:
                try:
                    verdict = await _maybe_await(hook(call))
                except Exception as e:  # noqa: BLE001 - 钩子自己出错也不执行 tool
                    verdict = f"PreToolUse hook failed: {type(e).__name__}: {e}"
                if isinstance(verdict, dict) and "args" in verdict:
                    try:  # 钩子改写了参数：重新校验，后面的钩子看到的是新参数
                        parsed = t.args_model(**verdict["args"])
                        args = verdict["args"]
                        call = ToolCall(name, args, call.skill, call.node, call.idempotent)
                        continue
                    except ValidationError as e:
                        verdict = f"PreToolUse hook produced invalid args: {e.errors()[0]['msg']}"
                reason = verdict.get("block") if isinstance(verdict, dict) else verdict
                if reason:
                    parsed = None
                    result = {"ok": False, "error": reason, "error_kind": ToolErrorKind.FORBIDDEN}
                    break
            if parsed is not None:
                max_attempts = 1 + (s.tool_retries if t.idempotent else 0)
                timeout = s.tool_timeout_ms / 1000
                while True:
                    attempts += 1
                    try:
                        data = await _invoke_once(t, parsed, ctx, timeout)
                        result = {"ok": True, "data": data}
                        break
                    except Exception as e:  # noqa: BLE001 - 失败交给编排层处理
                        kind = _classify(e)
                        msg = f"timeout after {s.tool_timeout_ms}ms" if kind is ToolErrorKind.TIMEOUT else f"{type(e).__name__}: {e}"
                        result = {"ok": False, "error": msg, "error_kind": kind}
                        if not should_retry(kind, t.idempotent, attempts, max_attempts):
                            break
                        await asyncio.sleep(backoff_ms(attempts, s.tool_backoff_ms) / 1000)
                for hook in ctx.hooks.after:
                    patch = await _maybe_await(hook(call, dict(result)))
                    if patch:
                        result.update(patch)
        if "error_kind" in result and isinstance(result["error_kind"], ToolErrorKind):
            result["error_kind"] = result["error_kind"].value
        if result["ok"]:
            try:
                result["content"] = (t.to_content or _default_content)(result["data"])
            except Exception:  # noqa: BLE001 - 渲染给模型的文本失败不影响结果本身
                result["content"] = _default_content(result["data"])
        else:
            result["content"] = f"[{result['error_kind']}] {result['error']}"  # pi：失败也作为 tool 结果交给模型
        await tracing.emit(
            "tool_execution_end", tool=name, span=span, ok=result["ok"], error_kind=result.get("error_kind"),
            attempts=attempts, latency_ms=round((time.perf_counter() - start) * 1000, 2), content=result["content"],
        )
    finally:
        tracing.span_var.reset(token)

    result["latency_ms"] = round((time.perf_counter() - start) * 1000, 2)
    result["attempts"] = attempts
    result["event"] = {
        **tracing.current(),
        "type": "tool",
        "tool": name,
        "args": args,
        "ok": result["ok"],
        "error": result.get("error"),
        "error_kind": result.get("error_kind"),
        "attempts": attempts,
        "latency_ms": result["latency_ms"],
        "span": span,
        "parent_span": parent,
    }
    return result


def call_tool(name: str, args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    """同步入口：CLI、离线脚本用。"""
    return tracing.run_sync(acall_tool(name, args, ctx))


async def gather_limited(factories: list[Callable[[], Awaitable[Any]]], limit: int) -> list[Any]:
    """并行执行，最多 limit 个同时在跑；返回值顺序和输入一致。

    用信号量限流，是为了不把下游一次打满：候选很多时，一次并发几十个详情请求，
    下游限流后大家一起超时、一起重试，反而更慢。
    """
    sem = asyncio.Semaphore(max(1, limit))

    async def run(f: Callable[[], Awaitable[Any]]) -> Any:
        async with sem:
            return await f()

    return await asyncio.gather(*(run(f) for f in factories))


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
    s = tracing.session_var.get()
    if s is None:
        raise RuntimeError("session tools must run inside the agent loop")
    return s


class UpdateStateArgs(BaseModel):
    ops: list[dict[str, Any]] = Field(
        default_factory=list,
        description="约束变化，每项 {op: set|unset|add|remove|reset, field, value}；"
        "field 取 category / budget_min / budget_max / brands_include / brands_exclude / features",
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


class LoadSkillArgs(BaseModel):
    name: str = Field(description="skill 名，取值见系统提示里的 skill 列表")


@tool(
    "load_skill",
    "加载一个 skill 的完整说明。加载后可用的工具切换成这个 skill 声明的那些",
    LoadSkillArgs,
    downstream="skills/*/SKILL.md",
    group="session",
    execution_mode="sequential",
    to_content=lambda r: r["instructions"],
)
def load_skill(a: LoadSkillArgs, ctx: ToolContext) -> dict[str, Any]:
    from .skills import SKILLS

    if a.name not in SKILLS:
        raise KeyError(f"unknown skill: {a.name}")
    spec = SKILLS[a.name]
    s = _session()
    s["skill"], s["intent"] = spec.name, spec.intent
    return {"name": spec.name, "allowed_tools": list(spec.tools), "instructions": spec.instructions}


class ShowArgs(BaseModel):
    product_ids: list[str] = Field(min_length=1, description="要推荐给用户的商品 ID，按推荐顺序")


@tool(
    "show_products",
    "把商品作为推荐展示给用户。会按当前约束重新核验，只展示通过的商品，价格用详情价",
    ShowArgs,
    downstream="证据层",
    group="session",
    execution_mode="sequential",
    to_content=lambda r: "\n".join(r["cards"]) if r["shown"] else f"没有可以展示的商品：{r['rejected']}",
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
    conf = round(mean(s["evidence"][p]["confidence"] for p in shown), 2)
    route = "recommend" if conf >= ctx.settings.min_confidence else "caveat"
    s["shown"], s["confidence"], s["route_hint"], s["shown_this_turn"] = shown, conf, route, True
    s["shown_snapshot"] = {
        "version": s.get("turn", 0),
        "items": [
            {"ord": i, "id": pid, "title": ctx.catalog[pid].title, "price": s["evidence"][pid]["verified_price"]}
            for i, pid in enumerate(shown, 1)
        ],
    }
    from .render import card

    cards = [line for i, pid in enumerate(shown, 1) for line in card(i, pid, ctx.catalog, s["evidence"][pid])]
    return {"shown": shown, "rejected": rejected, "cards": cards, "route": route, "confidence": conf}


# ---------- 文档生成 ----------


def render_markdown() -> str:
    """把注册表渲染成参数表，docs/tools.md 由它生成，保证文档和代码一致。"""
    out = ["| tool | 参数 | 类型 | 必填 | 说明 |", "| --- | --- | --- | --- | --- |"]
    for t in TOOLS.values():
        schema = t.args_model.model_json_schema()
        required = set(schema.get("required", []))
        for i, (pname, prop) in enumerate(schema["properties"].items()):
            typ = _type_of(prop)
            extra = []
            if "minimum" in prop:
                extra.append(f"≥{prop['minimum']}")
            if "maximum" in prop:
                extra.append(f"≤{prop['maximum']}")
            if "minItems" in prop:
                extra.append(f"至少 {prop['minItems']} 个")
            if "default" in prop and prop["default"] not in (None, [], {}):
                extra.append(f"默认 {prop['default']}")
            desc = prop.get("description", "") + (f"（{'，'.join(extra)}）" if extra else "")
            name_cell = f"`{t.name}`" if i == 0 else ""
            out.append(f"| {name_cell} | `{pname}` | {typ} | {'是' if pname in required else '否'} | {desc} |")
    return "\n".join(out)


def _type_of(prop: dict[str, Any]) -> str:
    if "anyOf" in prop:
        return " \\| ".join(_type_of(p) for p in prop["anyOf"])
    t = prop.get("type", "any")
    if t == "array":
        return f"list[{_type_of(prop.get('items', {}))}]"
    return {"string": "str", "integer": "int", "number": "float", "object": "dict", "null": "null"}.get(t, t)


if __name__ == "__main__":
    print(render_markdown())
