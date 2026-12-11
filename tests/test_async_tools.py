"""Tool 网关：asyncio 并行、超时取消、退避重试、contextvars、skill 白名单。"""

import asyncio
import contextvars
import time
from dataclasses import replace

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from pydantic import BaseModel

from shopping_agent import tracing
from shopping_agent.catalog import load_catalog
from shopping_agent.config import load_settings
from shopping_agent.harness import build_agent
from shopping_agent.tools import TOOLS, Tool, ToolContext, ToolUnavailable, acall_tool, call_tool, gather_limited

SETTINGS = replace(load_settings(), tool_backoff_ms=0)
CATALOG = load_catalog(SETTINGS.catalog_path)
CTX = ToolContext(CATALOG, SETTINGS)


class NoArgs(BaseModel):
    pass


@pytest.fixture
def temp_tool():
    """临时注册一个 tool，测试结束后删掉。"""
    added = []

    def register(name, fn, **kw):
        TOOLS[name] = Tool(name, "test", NoArgs, fn, **kw)
        added.append(name)

    yield register
    for n in added:
        TOOLS.pop(n, None)


# ---------- contextvars 的语义 ----------

request_var: contextvars.ContextVar[str] = contextvars.ContextVar("request", default="-")


def test_child_task_copies_context_at_creation():
    async def child(seen: list):
        seen.append(request_var.get())
        request_var.set("child")  # 只改子 Task 自己那份
        seen.append(request_var.get())

    async def main():
        request_var.set("parent")
        seen: list[str] = []
        t = asyncio.create_task(child(seen))
        request_var.set("parent-after")  # 子 Task 已经创建，看不到这次修改
        await t
        return seen, request_var.get()

    seen, parent_after = asyncio.run(main())
    assert seen == ["parent", "child"]
    assert parent_after == "parent-after"  # 子 Task 的 set 没有漏到父 Task


def test_context_copy_is_shallow():
    shared: contextvars.ContextVar[list] = contextvars.ContextVar("shared")

    async def child():
        shared.get().append("from-child")

    async def main():
        shared.set([])
        await asyncio.gather(child(), child())
        return shared.get()

    # 可变对象被父子共享：这就是 tracing 里只放不可变值的原因
    assert asyncio.run(main()) == ["from-child", "from-child"]


def test_run_sync_inside_running_loop_keeps_context():
    async def read():
        return tracing.trace_id_var.get()

    async def main():
        with tracing.scope(trace_id="req-42"):
            return tracing.run_sync(read())  # 已经在事件循环里：开新线程并带上 Context

    assert asyncio.run(main()) == "req-42"


# ---------- 并行与限流 ----------


def test_gather_limited_runs_concurrently_and_respects_limit():
    in_flight, peak = 0, 0

    async def job():
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.05)
        in_flight -= 1
        return 1

    start = time.perf_counter()
    out = asyncio.run(gather_limited([job] * 8, limit=4))
    elapsed = time.perf_counter() - start
    assert out == [1] * 8
    assert peak == 4
    assert elapsed < 0.15  # 串行要 0.4s；限流 4 个并发约 0.1s


def test_parallel_detail_calls_share_one_wait():
    slow = ToolContext(CATALOG, replace(SETTINGS, detail_latency_ms=50))

    async def main():
        jobs = [lambda pid=pid: acall_tool("get_product_detail", {"product_id": pid}, slow) for pid in ("E01", "E02", "E03", "E04", "E05")]
        return await gather_limited(jobs, limit=8)

    start = time.perf_counter()
    res = asyncio.run(main())
    assert all(r["ok"] for r in res)
    assert time.perf_counter() - start < 0.15  # 串行 250ms


# ---------- 超时、重试 ----------


def test_timeout_cancels_coroutine(temp_tool):
    cancelled = []

    async def hang(a, ctx):
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled.append(True)
            raise

    temp_tool("hang", hang)
    ctx = ToolContext(CATALOG, replace(SETTINGS, tool_timeout_ms=30, tool_retries=0))
    r = call_tool("hang", {}, ctx)
    assert r["error_kind"] == "timeout" and cancelled == [True]


def test_timeouts_do_not_exhaust_capacity():
    """Bad Case 2 的回归测试：以前 32 次超时会占满线程池，之后连 1ms 的 tool 都超时。"""
    slow = ToolContext(CATALOG, replace(SETTINGS, detail_latency_ms=3000, tool_timeout_ms=20, tool_retries=0))

    async def burst():
        jobs = [lambda: acall_tool("get_product_detail", {"product_id": "E01"}, slow)] * 32
        return await gather_limited(jobs, limit=32)

    start = time.perf_counter()
    res = asyncio.run(burst())
    assert all(r["error_kind"] == "timeout" for r in res)
    assert time.perf_counter() - start < 1.0  # 并行超时，而且超时后协程被取消，不会拖 3 秒
    ok = call_tool("search_products", {"category": "蓝牙耳机"}, ToolContext(CATALOG, replace(SETTINGS, tool_timeout_ms=20)))
    assert ok["ok"]


def test_transient_error_retried_then_succeeds(temp_tool):
    calls = []

    async def flaky(a, ctx):
        calls.append(1)
        if len(calls) < 2:
            raise ToolUnavailable("503")
        return "ok"

    temp_tool("flaky", flaky)
    r = call_tool("flaky", {}, ToolContext(CATALOG, replace(SETTINGS, tool_retries=2)))
    assert r["ok"] and r["attempts"] == 2


def test_write_tool_not_retried(temp_tool):
    async def add_to_cart(a, ctx):
        raise TimeoutError()

    temp_tool("add_to_cart", add_to_cart, idempotent=False)
    r = call_tool("add_to_cart", {}, ToolContext(CATALOG, replace(SETTINGS, tool_retries=3)))
    assert r["error_kind"] == "timeout" and r["attempts"] == 1  # 超时不代表没执行，不能重试


def test_internal_error_not_retried(temp_tool):
    async def buggy(a, ctx):
        raise ZeroDivisionError("bug")

    temp_tool("buggy", buggy)
    r = call_tool("buggy", {}, ToolContext(CATALOG, replace(SETTINGS, tool_retries=3)))
    assert r["error_kind"] == "internal" and r["attempts"] == 1


def test_backoff_grows_and_is_capped():
    from shopping_agent.recovery import backoff_ms

    assert backoff_ms(1, 100, jitter=0) == 100
    assert backoff_ms(3, 100, jitter=0) == 400
    assert backoff_ms(10, 100, cap_ms=500, jitter=0) == 500
    assert 50 <= backoff_ms(1, 100, jitter=0.5) <= 100


# ---------- skill 白名单与 span ----------


def test_tool_outside_skill_allowlist_is_forbidden():
    with tracing.scope(skill="clarify_need", allowed_tools=frozenset()):
        r = call_tool("search_products", {"category": "蓝牙耳机"}, CTX)
    assert r["error_kind"] == "forbidden" and r["attempts"] == 0


def test_tool_spans_hang_off_node_span():
    agent = build_agent(CATALOG, SETTINGS, InMemoryStore(), InMemorySaver())
    out = agent.invoke(
        {"user_id": "u", "query": "500以内的蓝牙耳机"},
        {"configurable": {"thread_id": "t", "request_id": "req-1"}},
    )
    turn = [e for e in out["trace"] if e["turn"] == out["turn"]]
    node_span = {e["node"]: e["span"] for e in turn if e["type"] == "node"}
    tools = [e for e in turn if e["type"] == "tool" and e["node"] == "gather_evidence"]
    assert len(tools) >= 4
    assert {e["parent_span"] for e in tools} == {node_span["gather_evidence"]}  # 并行子 Task 继承节点的 span
    assert len({e["span"] for e in tools}) == len(tools)  # 兄弟调用各自的 span 互不覆盖
    assert {e["trace_id"] for e in turn} == {"req-1"}
    assert {e["skill"] for e in tools} == {"product_discovery"}


def test_ainvoke_matches_invoke():
    q = "想买个500以内的蓝牙耳机，不要小米"
    a = build_agent(CATALOG, SETTINGS, InMemoryStore(), InMemorySaver())
    b = build_agent(CATALOG, SETTINGS, InMemoryStore(), InMemorySaver())
    sync = a.invoke({"user_id": "u", "query": q}, {"configurable": {"thread_id": "t"}})
    asy = asyncio.run(b.ainvoke({"user_id": "u", "query": q}, {"configurable": {"thread_id": "t"}}))
    assert (sync["route"], sync["shown"], sync["response"]) == (asy["route"], asy["shown"], asy["response"])
