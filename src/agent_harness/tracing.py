"""运行时上下文：用 contextvars 在调用链里传递 trace_id / 轮次 / 步骤 / skill / span / 会话。

为什么不用全局变量，也不用 threading.local：
- 主循环的一步里会用 asyncio.gather 并行执行多个 tool 调用，这些协程跑在同一个线程里，
  threading.local 区分不出它们；
- 服务端同时处理多个请求，全局变量会串号。

ContextVar 在 asyncio 里的语义（tests/test_async_tools.py 里有对应的测试）：
1. 创建 Task 时复制一份当前 Context（copy_context），所以子 Task 能读到父 Task
   在“创建它之前”设的值；创建之后父 Task 再改，子 Task 看不到；
2. 子 Task 里 set 只改自己那份副本，不影响父 Task，也不影响兄弟 Task；
3. 复制是浅拷贝：ContextVar 里放 list / dict 这类可变对象时，父子拿到的是同一个对象，
   一边 append 另一边也能看到。所以这里只放不可变的值（str、int、frozenset）；
4. 线程不会自动继承 Context：asyncio.to_thread 内部会 copy_context().run()，
   自己用 ThreadPoolExecutor / threading.Thread 时要手动 ctx.run(...)。

进程边界（HTTP 请求）不依赖 contextvars 隐式传递：trace_id 由服务层从 X-Request-ID 显式传给
loop.AgentRuntime.run_turn()，在每轮入口 set；主循环每一步再 set 自己的步骤名、span 和 tool 白名单。
"""

from __future__ import annotations

import asyncio
import contextvars
import threading
import uuid
from contextlib import contextmanager
from typing import Any, Coroutine, Iterator, TypeVar

T = TypeVar("T")

trace_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("trace_id", default="-")
turn_var: contextvars.ContextVar[int] = contextvars.ContextVar("turn", default=0)
node_var: contextvars.ContextVar[str] = contextvars.ContextVar("node", default="-")
skill_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("skill", default=None)
span_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("span", default=None)
# 当前 skill 允许调用的 tool；None 表示不限制（单测、离线脚本直接调 tool 的场景）。
# 主循环放的是一个函数，调用时才算：同一步里先 load_skill 再调它的工具，按加载后的 skill 判断
allowed_tools_var: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "allowed_tools", default=None
)

_VARS: dict[str, contextvars.ContextVar[Any]] = {
    "trace_id": trace_id_var,
    "turn": turn_var,
    "node": node_var,
    "skill": skill_var,
    "span": span_var,
    "allowed_tools": allowed_tools_var,
}


def new_span_id() -> str:
    return uuid.uuid4().hex[:8]


@contextmanager
def scope(**values: Any) -> Iterator[None]:
    """临时设置若干上下文变量，退出时用 token 恢复成原来的值（异常时也恢复）。"""
    tokens = [(_VARS[k], _VARS[k].set(v)) for k, v in values.items()]
    try:
        yield
    finally:
        for var, token in reversed(tokens):
            var.reset(token)


def current() -> dict[str, Any]:
    """trace 事件里需要的上下文快照。"""
    return {
        "trace_id": trace_id_var.get(),
        "turn": turn_var.get(),
        "node": node_var.get(),
        "skill": skill_var.get(),
    }


def run_sync(coro: Coroutine[Any, Any, T]) -> T:
    """在同步代码里跑一个协程。

    - 当前线程没有事件循环：直接 asyncio.run。asyncio.run 创建的 Task 会复制当前 Context，
      所以外面设的 trace_id、skill 在协程里都能读到；
    - 当前线程已经在跑事件循环（同步函数被 async 代码间接调用）：不能嵌套 asyncio.run，
      开一个新线程跑，并手动把当前 Context 带过去。
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    ctx = contextvars.copy_context()
    box: dict[str, Any] = {}

    def target() -> None:
        try:
            box["value"] = ctx.run(asyncio.run, coro)
        except BaseException as e:  # noqa: BLE001 - 原样抛回调用方
            box["error"] = e

    t = threading.Thread(target=target, name="run_sync")
    t.start()
    t.join()
    if "error" in box:
        raise box["error"]
    return box["value"]


# ---------- 事件流（参考 pi-agent-core 的事件模型） ----------
#
# 调用方（比如 SSE 接口）把一个回调放进 sink_var，执行过程中各处调用 emit() 推事件：
#   agent_start -> node_start / tool_execution_start / tool_execution_end / node_end ... -> message_end -> agent_end
# 回调可以是普通函数（如 asyncio.Queue.put_nowait）或协程函数。没有设置回调时 emit 什么都不做。
# 回调和执行图必须在同一个事件循环里：流式接口只走 ainvoke。

EventSink = Any  # Callable[[dict], None | Awaitable[None]]
sink_var: contextvars.ContextVar[EventSink | None] = contextvars.ContextVar("event_sink", default=None)


async def emit(event_type: str, **data: Any) -> None:
    sink = sink_var.get()
    if sink is None:
        return
    import time

    event = {"type": event_type, **current(), "ts": round(time.time(), 3), **data}
    r = sink(event)
    if asyncio.iscoroutine(r):
        await r


# 当前这一轮的会话状态（dict）。会话工具和内置钩子从这里读写。
# 放在 contextvar 里而不是 ToolContext 上：服务端同时跑多个会话，ToolContext 是共享的。
session_var: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar("session", default=None)
