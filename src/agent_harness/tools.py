"""工具注册表 + 统一的调用网关。所有领域共用。

每个 Agent 有自己的 ToolRegistry（购物、截止日期提醒……），网关只有一份：

1. **参数**：pydantic 校验，失败直接返回 invalid_args，不调下游，也不重试；
2. **PreToolUse 门控**（参考 Claude Code PreToolUse / pi beforeToolCall）：依次执行，
   返回原因就拒绝（forbidden），返回 {"args": ...} 就改写参数再校验一次。
   内置：skill 白名单（skill_allowlist_hook）、权限（permissions.permission_hook）；
3. **超时**：异步工具用 asyncio.wait_for，超时会取消协程；
4. **重试**：只有 timeout / unavailable、只有只读工具才重试，指数退避 + 抖动（errors.should_retry）；
5. **PostToolUse**：可以改写结果；领域用它把结果记进会话状态；
6. **返回**：{"ok", "data" | "error", "error_kind", "content", "latency_ms", "attempts", "event"}，失败不抛异常。
   data 给代码，content 给模型（参考 pi 的 content / details）；
7. **观测**：每次调用一个 span（parent 是主循环这一步的 span），推 tool_execution_start / end 事件。
"""

from __future__ import annotations

import asyncio
import inspect
import json
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Iterable, Literal

from pydantic import BaseModel, ValidationError

from . import tracing
from .errors import ToolErrorKind, backoff_ms, should_retry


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


# PreToolUse：返回 None 放行；返回 str 或 {"block": 原因} 拒绝；返回 {"args": 新参数} 改写参数后再校验一次
BeforeHook = Callable[[ToolCall], "str | dict | None | Awaitable[str | dict | None]"]
# PostToolUse：返回一个 dict 就用它更新结果（比如替换 data / content）；返回 None 不改
AfterHook = Callable[[ToolCall, dict], "dict | None | Awaitable[dict | None]"]


def current_session() -> dict[str, Any] | None:
    """当前这一轮的会话状态（主循环放进 contextvar）。工具和钩子从这里读写。"""
    return tracing.session_var.get()


def require_session() -> dict[str, Any]:
    s = current_session()
    if s is None:
        raise RuntimeError("this tool must run inside the agent loop")
    return s


def skill_allowlist_hook(call: ToolCall) -> str | None:
    """内置门控：当前 skill 没声明的工具不能调。白名单由主循环每一步放进 contextvars。"""
    allowed = tracing.allowed_tools_var.get()
    if callable(allowed):  # 主循环放的是函数：按调用那一刻已加载的 skill 算（同一步里先 load_skill 再调它的工具）
        allowed = allowed()
    if allowed is not None and call.name not in allowed:
        return f"tool {call.name} is not declared by skill {call.skill}"
    return None


@dataclass
class ToolHooks:
    before: list[BeforeHook] = field(default_factory=lambda: [skill_allowlist_hook])
    after: list[AfterHook] = field(default_factory=list)


@dataclass
class Tool:
    name: str
    description: str
    args_model: type[BaseModel]
    fn: Callable[[Any, Any], Any]
    idempotent: bool = True  # 只读工具可以安全重试；写操作不能
    downstream: str = ""
    # 同步函数里有阻塞 I/O 时设为 True，放到线程里跑（超时取消不了，下游客户端优先用异步的）
    blocking: bool = False
    # 一批调用里只要有一个是 sequential，整批就串行（参考 pi 的 executionMode）
    execution_mode: Literal["parallel", "sequential"] = "parallel"
    to_content: Callable[[Any], str] | None = None  # data -> 给模型看的文本
    group: str = "domain"  # domain | session | core

    @property
    def is_async(self) -> bool:
        return inspect.iscoroutinefunction(self.fn)

    def schema(self) -> dict[str, Any]:
        """OpenAI 兼容的 function calling 格式。"""
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": self.args_model.model_json_schema()},
        }


class ToolRegistry:
    """一个 Agent 能用的全部工具。"""

    def __init__(self) -> None:
        self.tools: dict[str, Tool] = {}

    def add(self, t: Tool) -> Tool:
        self.tools[t.name] = t
        return t

    def tool(self, name: str, description: str, args_model: type[BaseModel], downstream: str = "", **kw: Any):
        def deco(fn):
            self.add(Tool(name, description, args_model, fn, downstream=downstream, **kw))
            return fn

        return deco

    def get(self, name: str) -> Tool | None:
        return self.tools.get(name)

    def __contains__(self, name: str) -> bool:
        return name in self.tools

    def __getitem__(self, name: str) -> Tool:
        return self.tools[name]

    def names(self) -> list[str]:
        return list(self.tools)

    def schemas(self, names: Iterable[str] | None = None) -> list[dict[str, Any]]:
        keep = set(names) if names is not None else None
        return [t.schema() for t in self.tools.values() if keep is None or t.name in keep]

    def render_markdown(self) -> str:
        """参数表（文档用），保证文档和代码一致。"""
        out = ["| tool | 参数 | 类型 | 必填 | 说明 |", "| --- | --- | --- | --- | --- |"]
        for t in self.tools.values():
            schema = t.args_model.model_json_schema()
            required = set(schema.get("required", []))
            for i, (pname, prop) in enumerate(schema.get("properties", {}).items()):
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
                out.append(f"| {name_cell} | `{pname}` | {_type_of(prop)} | {'是' if pname in required else '否'} | {desc} |")
        return "\n".join(out)


@dataclass
class ToolContext:
    """网关需要的东西：settings（超时、重试）、registry、hooks。领域可以用自己的 dataclass，只要有这几个属性。"""

    settings: Any
    registry: ToolRegistry
    hooks: ToolHooks = field(default_factory=ToolHooks)
    env: dict[str, Any] = field(default_factory=dict)


def _classify(e: BaseException) -> ToolErrorKind:
    if isinstance(e, (asyncio.TimeoutError, TimeoutError)):
        return ToolErrorKind.TIMEOUT
    if isinstance(e, (ConnectionError, ToolUnavailable)):
        return ToolErrorKind.UNAVAILABLE
    if isinstance(e, LookupError):  # KeyError / IndexError：要的东西不存在
        return ToolErrorKind.NOT_FOUND
    return ToolErrorKind.INTERNAL


async def _invoke_once(t: Tool, args: BaseModel, ctx: Any, timeout: float) -> Any:
    if t.is_async:
        return await asyncio.wait_for(t.fn(args, ctx), timeout)
    if t.blocking:
        return await asyncio.wait_for(asyncio.to_thread(t.fn, args, ctx), timeout)
    return t.fn(args, ctx)  # 纯计算、微秒级，直接调用


async def maybe_await(x: Any) -> Any:
    return await x if inspect.isawaitable(x) else x


def _default_content(data: Any, limit: int = 400) -> str:
    text = json.dumps(data, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[: limit - 3] + "..."


async def acall_tool(name: str, args: dict[str, Any], ctx: Any) -> dict[str, Any]:
    start = time.perf_counter()
    s = ctx.settings
    attempts = 0
    result: dict[str, Any]
    parent = tracing.span_var.get()
    span = tracing.new_span_id()
    token = tracing.span_var.set(span)  # 只影响当前 Task；并行的兄弟调用各有各的 span
    try:
        await tracing.emit("tool_execution_start", tool=name, args=args, span=span, parent_span=parent)
        t = ctx.registry.get(name)
        parsed = None
        if t is None:
            result = {"ok": False, "error": f"unknown tool: {name}", "error_kind": ToolErrorKind.UNKNOWN_TOOL}
        else:
            try:
                parsed = t.args_model(**args)
            except ValidationError as e:  # 参数错误重试也没用，直接返回
                result = {"ok": False, "error": f"invalid args: {e.errors()[0]['msg']}", "error_kind": ToolErrorKind.INVALID_ARGS}
        sess = tracing.session_var.get()
        skill = sess.get("skill") if sess is not None else tracing.skill_var.get()
        call = ToolCall(name, args, skill, tracing.node_var.get(), t.idempotent if t else True)
        if parsed is not None:
            for hook in ctx.hooks.before:
                try:
                    verdict = await maybe_await(hook(call))
                except Exception as e:  # noqa: BLE001 - 钩子自己出错也不执行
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
                        result = {"ok": True, "data": await _invoke_once(t, parsed, ctx, timeout)}
                        break
                    except Exception as e:  # noqa: BLE001 - 失败交给编排层处理
                        kind = _classify(e)
                        msg = f"timeout after {s.tool_timeout_ms}ms" if kind is ToolErrorKind.TIMEOUT else f"{type(e).__name__}: {e}"
                        result = {"ok": False, "error": msg, "error_kind": kind}
                        if not should_retry(kind, t.idempotent, attempts, max_attempts):
                            break
                        await asyncio.sleep(backoff_ms(attempts, s.tool_backoff_ms) / 1000)
                for hook in ctx.hooks.after:
                    patch = await maybe_await(hook(call, dict(result)))
                    if patch:
                        result.update(patch)
        if isinstance(result.get("error_kind"), ToolErrorKind):
            result["error_kind"] = result["error_kind"].value
        if result["ok"]:
            try:
                result["content"] = (t.to_content or _default_content)(result["data"])
            except Exception:  # noqa: BLE001 - 渲染给模型的文本失败不影响结果本身
                result["content"] = _default_content(result["data"])
        else:
            result["content"] = f"[{result['error_kind']}] {result['error']}"  # 失败也作为工具结果交给模型
        await tracing.emit(
            "tool_execution_end", tool=name, span=span, ok=result["ok"], error_kind=result.get("error_kind"),
            attempts=attempts, latency_ms=round((time.perf_counter() - start) * 1000, 2), content=result["content"],
        )
    finally:
        tracing.span_var.reset(token)

    result["latency_ms"] = round((time.perf_counter() - start) * 1000, 2)
    result["attempts"] = attempts
    result["event"] = {
        **tracing.current(), "skill": call.skill, "type": "tool", "tool": name, "args": args, "ok": result["ok"],
        "error": result.get("error"), "error_kind": result.get("error_kind"), "attempts": attempts,
        "latency_ms": result["latency_ms"], "span": span, "parent_span": parent,
    }
    return result


def call_tool(name: str, args: dict[str, Any], ctx: Any) -> dict[str, Any]:
    """同步入口：CLI、离线脚本用。"""
    return tracing.run_sync(acall_tool(name, args, ctx))


async def gather_limited(factories: list[Callable[[], Awaitable[Any]]], limit: int) -> list[Any]:
    """并行执行，最多 limit 个同时在跑；返回值顺序和输入一致。"""
    sem = asyncio.Semaphore(max(1, limit))

    async def run(f: Callable[[], Awaitable[Any]]) -> Any:
        async with sem:
            return await f()

    return await asyncio.gather(*(run(f) for f in factories))


def _type_of(prop: dict[str, Any]) -> str:
    if "anyOf" in prop:
        return " \\| ".join(_type_of(p) for p in prop["anyOf"])
    if "enum" in prop and "type" not in prop:
        return "enum"
    t = prop.get("type", "any")
    if t == "array":
        return f"list[{_type_of(prop.get('items', {}))}]"
    return {"string": "str", "integer": "int", "number": "float", "object": "dict", "null": "null"}.get(t, t)
