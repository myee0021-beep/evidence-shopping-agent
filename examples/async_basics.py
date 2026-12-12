"""asyncio 基础：协程 vs 线程、contextvars 在父子 Task 之间怎么传、超时取消。每一段都是 assert，跑通就说明结论成立。

    python examples/async_basics.py

对应仓库里的用法：tool 网关用 asyncio.gather + 信号量并发拉商品信息（agent_harness/tools.py 的 gather_limited）；
trace_id、当前 skill、会话状态放在 contextvars 里（agent_harness/tracing.py），并发的子 Task 各自读到正确的值。
"""

from __future__ import annotations

import asyncio
import contextvars
import threading
import time

request_id: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")


# ---------- 1. 协程 vs 线程 ----------
# 线程：操作系统调度，抢占式切换；CPython 有 GIL，同一时刻只有一个线程执行 Python 字节码，
#       所以线程适合 I/O 密集，CPU 密集要用多进程。线程之间共享内存，要自己加锁。
# 协程：一个线程里的事件循环调度，只在 await 处主动让出（协作式），切换开销小，可以开上万个；
#       一个协程里写了阻塞调用（time.sleep、同步 HTTP），会卡住整个事件循环，要换成异步版本或丢进 asyncio.to_thread。


async def io_call(ms: int) -> int:
    await asyncio.sleep(ms / 1000)  # 模拟一次 RPC：等待期间让出事件循环
    return ms


async def demo_concurrency() -> None:
    t = time.perf_counter()
    await asyncio.gather(*(io_call(50) for _ in range(10)))  # 10 个 50ms 的 I/O，并发约 50ms
    assert time.perf_counter() - t < 0.3

    t = time.perf_counter()
    for _ in range(3):
        await io_call(50)  # 串行：约 150ms
    assert time.perf_counter() - t >= 0.15

    # 在协程里调用阻塞函数会卡住整个循环；丢到线程池里就不会
    t = time.perf_counter()
    await asyncio.gather(asyncio.to_thread(time.sleep, 0.05), asyncio.to_thread(time.sleep, 0.05))
    assert time.perf_counter() - t < 0.09


# ---------- 2. contextvars：父子 Task ----------
# asyncio.create_task / gather 创建 Task 时，复制“创建那一刻”的 Context：
#   - 子 Task 能读到父协程当时设的值；
#   - 子 Task 里 set 只改自己那份副本，不影响父协程，也不影响兄弟 Task；
#   - 父协程在子 Task 创建之后再 set，已经创建的子 Task 看不到。
# 线程不一样：新线程默认是空 Context，要 contextvars.copy_context().run(...) 手动带过去（tracing.run_sync 就是这么做的）。


async def child(name: str) -> tuple[str, str]:
    seen = request_id.get()
    request_id.set(f"changed-by-{name}")  # 只改子 Task 自己的副本
    await asyncio.sleep(0)
    return seen, request_id.get()


async def demo_contextvars() -> None:
    request_id.set("req-1")
    (a_seen, a_after), (b_seen, b_after) = await asyncio.gather(child("a"), child("b"))
    assert a_seen == b_seen == "req-1"  # 继承父的值
    assert (a_after, b_after) == ("changed-by-a", "changed-by-b")  # 兄弟之间互不影响
    assert request_id.get() == "req-1"  # 父协程没被子 Task 改掉

    task = asyncio.create_task(child("c"))  # 这一刻复制 Context
    request_id.set("req-2")  # 之后再改，已经创建的子 Task 看不到
    seen, _ = await task
    assert seen == "req-1"

    box = {}
    threading.Thread(target=lambda: box.setdefault("v", request_id.get())).start()
    await asyncio.sleep(0.01)
    assert box["v"] == "-"  # 普通线程拿不到
    ctx = contextvars.copy_context()
    threading.Thread(target=lambda: box.__setitem__("v", ctx.run(request_id.get))).start()
    await asyncio.sleep(0.01)
    assert box["v"] == "req-2"  # 手动带过去就有


# ---------- 3. 超时会真正取消协程 ----------


async def demo_timeout() -> None:
    finished = []

    async def slow() -> None:
        await asyncio.sleep(1)
        finished.append(True)

    try:
        await asyncio.wait_for(slow(), timeout=0.05)
    except asyncio.TimeoutError:
        pass
    await asyncio.sleep(0.05)
    assert not finished  # 协程被取消了，不会在后台继续跑（线程池 + future.result(timeout) 做不到，见 Bad Case 2）


async def main() -> None:
    await demo_concurrency()
    await demo_contextvars()
    await demo_timeout()
    print("协程并发、contextvars 继承与隔离、超时取消：全部符合预期")


if __name__ == "__main__":
    asyncio.run(main())
