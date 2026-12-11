"""Tools：Product Discovery 的原子能力 + 统一的调用网关。

Tool 和 Skill 是两层（Skill 见 skills.py）：
- **Tool** 是原子能力，一次调用对应一次下游请求（搜索服务、详情服务……），有固定的参数 schema；
- **Skill** 是一个完整的子任务（商品发现、对比、追问……），声明“什么条件下用我”和“我要用哪些 tool”。

Product Discovery 一共 5 个 tool（参数和返回值见 docs/tools.md，可用 `python -m shopping_agent.tools` 重新生成）：

| tool | 下游 | 只读 | I/O |
| --- | --- | --- | --- |
| search_products | 搜索服务 | 是 | 同步计算 |
| filter_by_attributes | 属性服务 | 是 | 同步计算 |
| get_product_detail | 商品详情服务（RPC） | 是 | 异步 |
| verify_evidence | 价格 / 库存 / 店铺服务 | 是 | 同步计算 |
| compare_products | 详情 + 证据 | 是 | 同步计算 |

所有调用都经过 acall_tool()（异步）或 call_tool()（同步包装）：

1. **权限**：当前 skill 没声明的 tool 直接拒绝（error_kind=forbidden），不调下游；
2. **参数**：pydantic 校验，失败直接返回 invalid_args，不调下游，也不重试；
3. **超时**：异步 tool 用 asyncio.wait_for，超时会真正取消协程。
   以前用线程池 + future.result(timeout)，超时只是不等了，线程还在跑，
   线程池被慢请求占满后连健康的 tool 都会超时（docs/bad_cases.md 的 Bad Case 2）；
4. **重试**：只有 timeout / unavailable、只有只读 tool 才重试，指数退避 + 抖动（recovery.should_retry）；
5. **返回**：{"ok", "data" | "error", "error_kind", "latency_ms", "attempts", "event"}，失败不抛异常，
   交给编排层（recovery.decide）决定重规划、追问还是兜底；
6. **观测**：每次调用生成一个 span，parent 是当前节点的 span；trace_id、轮次、节点、skill 从 contextvars 读。
"""

from __future__ import annotations

import asyncio
import inspect
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from pydantic import BaseModel, Field, ValidationError

from . import retrieval, tracing
from .catalog import Catalog
from .config import Settings
from .evidence import build_evidence, hard_violations
from .recovery import ToolErrorKind, backoff_ms, should_retry


class ToolUnavailable(Exception):
    """下游暂时不可用（连接失败、限流、5xx）。可以重试。"""


@dataclass
class ToolContext:
    catalog: Catalog
    settings: Settings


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


async def acall_tool(name: str, args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    start = time.perf_counter()
    s = ctx.settings
    attempts = 0
    result: dict[str, Any]
    parent = tracing.span_var.get()
    span = tracing.new_span_id()
    token = tracing.span_var.set(span)  # 只影响当前 Task；并行的兄弟调用各有各的 span
    try:
        allowed = tracing.allowed_tools_var.get()
        t = TOOLS.get(name)
        if t is None:
            result = {"ok": False, "error": f"unknown tool: {name}", "error_kind": ToolErrorKind.UNKNOWN_TOOL}
        elif allowed is not None and name not in allowed:
            skill = tracing.skill_var.get()
            result = {
                "ok": False,
                "error": f"tool {name} is not declared by skill {skill}",
                "error_kind": ToolErrorKind.FORBIDDEN,
            }
        else:
            try:
                parsed = t.args_model(**args)
            except ValidationError as e:  # 参数错误重试也没用，直接返回
                parsed = None
                result = {
                    "ok": False,
                    "error": f"invalid args: {e.errors()[0]['msg']}",
                    "error_kind": ToolErrorKind.INVALID_ARGS,
                }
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
    finally:
        tracing.span_var.reset(token)

    if "error_kind" in result:
        result["error_kind"] = result["error_kind"].value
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
    """同步入口：CLI、离线脚本、同步节点用。"""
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
)
def search_products(a: SearchArgs, ctx: ToolContext) -> list[str]:
    return retrieval.search(ctx.catalog, a.model_dump(exclude={"limit"}), a.limit)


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
)
def verify_evidence(a: VerifyArgs, ctx: ToolContext) -> dict[str, Any]:
    p = ctx.catalog[a.product_id]
    ev = build_evidence(p, ctx.settings)
    ev["violations"] = hard_violations(p, ev, a.constraints)
    ev["usable"] = not ev["violations"]
    return ev


class CompareArgs(BaseModel):
    product_ids: list[str] = Field(min_length=2, description="要对比的商品 ID")


@tool("compare_products", "按详情价对比多个商品的价格、评分、商家和属性", CompareArgs, downstream="详情 + 证据")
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
