"""对外的服务层：把主循环（loop.AgentRuntime）包成一个有明确输入输出的接口。

接入方式只有一种：**HTTP API**（server.py）。Python SDK（client.py）是 HTTP 的薄封装，
CLI 和单测直接用这里的 ShoppingAgent，走的是同一份逻辑。

    平台 / 前端 --HTTP--> server.py --> ShoppingAgent.achat() --> 主循环（模型 + 工具 + 钩子） --> 下游服务
    Python 调用方 --> client.py --HTTP--> （同上）

服务层负责执行图之外、但上线必须有的几件事：
- **会话归属**：thread_id 第一次使用时绑定 user_id，别人拿着同一个 thread_id 读写会被拒绝；
- **同一会话串行**：同一个 thread_id 的两个请求同时到达时排队执行。否则两个请求读到同一份
  会话快照，各自合并完再写回，后写的会覆盖先写的那一轮（丢失更新）；
- **幂等**：客户端重试时带同一个 request_id，服务端直接返回上次的结果，不会把一轮对话执行两次；
- **响应契约**：只返回前端需要的字段（商品卡片、说明、路由），trace 只在 debug 时返回；
- **事件流**（参考 pi-agent-core）：astream() 把执行过程中的事件实时推出去，供 SSE 接口使用；
- **会话日志与分叉**（参考 pi 的 session 树）：每轮追加一条 JSONL 记录；fork() 从某一轮分出新会话。
"""

from __future__ import annotations

import asyncio
import uuid
from collections import OrderedDict, defaultdict
from typing import Any, AsyncIterator

from pydantic import BaseModel, Field

from .catalog import Catalog, load_catalog
from .config import Settings, load_settings
from .evidence import describe_issues
from . import tracing
from .loop import AgentHooks, build_agent
from .sessions import SessionLog, turn_entry
from .store import KVStore, SessionStore
from .skills import SKILLS
from .tools import TOOLS, ToolHooks


class ChatRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=64)
    query: str = Field(min_length=1, max_length=500)
    thread_id: str | None = Field(None, max_length=64, description="不传就开一个新会话")


class ProductCard(BaseModel):
    ord: int
    id: str
    title: str
    price: int = Field(description="详情页核验过的价格")
    in_stock: bool
    link: str
    notes: list[str] = Field(default_factory=list, description="证据问题：价格冲突、信息过期等")


class ChatResponse(BaseModel):
    request_id: str
    thread_id: str
    turn: int
    skill: str | None  # 这一轮最后加载的 skill
    skills: list[str] = Field(default_factory=list)  # 这一轮按顺序加载过的 skill
    route: str
    response: str
    products: list[ProductCard] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    trace: list[dict[str, Any]] | None = None


class ThreadAccessError(Exception):
    """thread_id 不存在或不属于这个用户。两种情况返回同一个错误，不泄露别人的会话是否存在。"""


class ForkError(ValueError):
    """要分叉的那一轮不存在（还没跑到，或者轮次写错了）。"""


class ShoppingAgent:
    def __init__(
        self,
        settings: Settings | None = None,
        catalog: Catalog | None = None,
        store: KVStore | None = None,
        state_store: SessionStore | None = None,
        parser: Any = None,
        idempotency_cache_size: int = 1024,
        hooks: ToolHooks | None = None,
        sessions: SessionLog | None = None,
        model: Any = None,
        agent_hooks: AgentHooks | None = None,
    ):
        self.settings = settings or load_settings()
        self.catalog = catalog or load_catalog(self.settings.catalog_path)
        self.agent = build_agent(
            self.catalog,
            self.settings,
            store,
            state_store,
            parser,
            hooks=hooks,
            agent_hooks=agent_hooks,
            model=model,
        )
        self.sessions = sessions or SessionLog(self.settings.session_dir)
        # 生产环境这两张表放在 Redis / 数据库里，和 checkpoint 一起按 thread_id 存
        self._owners: dict[str, str] = {}
        self._locks: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._responses: OrderedDict[tuple[str, str], ChatResponse] = OrderedDict()
        self._cache_size = idempotency_cache_size

    # ---------- 会话 ----------

    def _bind(self, user_id: str, thread_id: str | None) -> str:
        if thread_id is None:
            thread_id = uuid.uuid4().hex[:12]
        owner = self._owners.setdefault(thread_id, user_id)
        if owner != user_id:
            raise ThreadAccessError(thread_id)
        if not self.sessions.has(thread_id):
            self.sessions.append(thread_id, {"type": "session", "user_id": user_id, "forked_from": None})
        return thread_id

    def _check_owner(self, user_id: str, thread_id: str) -> None:
        if self._owners.get(thread_id) != user_id:
            raise ThreadAccessError(thread_id)

    def _config(self, thread_id: str, request_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": thread_id, "request_id": request_id}}

    # ---------- 对话 ----------

    async def achat(self, req: ChatRequest, request_id: str | None = None, debug: bool = False) -> ChatResponse:
        request_id = request_id or uuid.uuid4().hex
        thread_id = self._bind(req.user_id, req.thread_id)
        key = (thread_id, request_id)
        with tracing.scope(trace_id=request_id):
            await tracing.emit("agent_start", thread_id=thread_id, query=req.query)
            async with self._locks[thread_id]:
                if key in self._responses:  # 客户端重试：同一个 request_id 只执行一次
                    resp = self._responses[key]
                else:
                    out = await self.agent.ainvoke({"user_id": req.user_id, "query": req.query}, self._config(thread_id, request_id))
                    self.sessions.append(thread_id, turn_entry(out, request_id, req.query))
                    resp = self._to_response(out, thread_id, request_id, debug)
                    self._remember(key, resp)
                    if self.agent.pending_memory:
                        # 长期记忆在回复之后写：排到事件循环里，当前请求先返回（生产上换成消息队列 + 后台 worker）
                        asyncio.get_running_loop().call_soon(self.agent.flush_memory)
            await tracing.emit("agent_end", response=resp.model_dump(exclude_none=True))
            return resp

    async def astream(self, req: ChatRequest, request_id: str | None = None) -> AsyncIterator[dict[str, Any]]:
        """边执行边推事件。最后一条是 agent_end（带完整响应）或 error。

        做法：把 queue.put_nowait 放进 tracing.sink_var，再 create_task 跑 achat。
        Task 创建时复制当前 Context，所以主循环的每一步、每次 tool 调用 emit 的事件都进这个队列。
        """
        request_id = request_id or uuid.uuid4().hex
        self._bind(req.user_id, req.thread_id)  # 会话不属于这个用户：在开始推流之前就抛出
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        token = tracing.sink_var.set(queue.put_nowait)
        try:
            task = asyncio.create_task(self.achat(req, request_id=request_id))
        finally:
            tracing.sink_var.reset(token)
        while True:
            getter = asyncio.create_task(queue.get())
            done, _ = await asyncio.wait({getter, task}, return_when=asyncio.FIRST_COMPLETED)
            if getter in done:
                event = getter.result()
                yield event
                if event["type"] == "agent_end":
                    break
                continue
            getter.cancel()
            while not queue.empty():  # 任务结束前推的事件先吐完
                event = queue.get_nowait()
                yield event
                if event["type"] == "agent_end":
                    return
            if task.exception() is not None:
                yield {"type": "error", "trace_id": request_id, "error": f"{type(task.exception()).__name__}: {task.exception()}"}
            return

    def chat(self, req: ChatRequest, request_id: str | None = None, debug: bool = False) -> ChatResponse:
        """同步版本，给 CLI 和脚本用（单用户，不做并发控制，不推事件）。"""
        request_id = request_id or uuid.uuid4().hex
        thread_id = self._bind(req.user_id, req.thread_id)
        out = self.agent.invoke({"user_id": req.user_id, "query": req.query}, self._config(thread_id, request_id))
        self.sessions.append(thread_id, turn_entry(out, request_id, req.query))
        resp = self._to_response(out, thread_id, request_id, debug)
        self.agent.flush_memory()  # 同步入口（CLI、脚本）：回复算完再写
        return resp

    # ---------- 会话树 ----------

    def fork(self, user_id: str, thread_id: str, turn: int) -> dict[str, Any]:
        """从第 turn 轮结束时的状态分出一个新会话（参考 pi 的 /fork）。

        原会话不受影响。新会话继承那一轮的约束、展示快照和对话历史，下一轮从 turn + 1 开始。
        会话状态存储每一轮结束都存一份快照，取出第 turn 轮的那份，写到新的 thread_id 下。
        """
        self._check_owner(user_id, thread_id)
        new_id = uuid.uuid4().hex[:12]
        if not self.agent.fork(thread_id, turn, new_id):
            raise ForkError(f"turn {turn} not found in thread {thread_id}")
        self._owners[new_id] = user_id
        # 在完整路径里找：分叉出来的会话再分叉时，那一轮可能记在祖先会话里
        parent = next((e for e in reversed(self.sessions.path(thread_id)) if e["type"] == "turn" and e["turn"] == turn), None)
        self.sessions.append(
            new_id,
            {"type": "session", "user_id": user_id, "forked_from": {"thread_id": thread_id, "turn": turn}},
            parent_id=parent["id"] if parent else None,
        )
        return {"thread_id": new_id, "forked_from": {"thread_id": thread_id, "turn": turn}}

    def log(self, user_id: str, thread_id: str, full_path: bool = True) -> list[dict[str, Any]]:
        """会话日志。full_path=True 时沿 parent_id 一直走到根，包括分叉前原会话里的那几轮。"""
        self._check_owner(user_id, thread_id)
        return self.sessions.path(thread_id) if full_path else self.sessions.entries(thread_id)

    def state(self, user_id: str, thread_id: str) -> dict[str, Any]:
        self._check_owner(user_id, thread_id)
        v = self.agent.state(thread_id)
        return {
            "thread_id": thread_id,
            "turn": v.get("turn", 0),
            "skill": v.get("skill"),
            "constraints": v.get("constraints", {}),
            "shown": v.get("shown_snapshot", {}),
            "context": v.get("context", {}),
        }

    @staticmethod
    def tools() -> list[dict[str, Any]]:
        return [t.schema() for t in TOOLS.values()]

    @staticmethod
    def skills() -> list[dict[str, Any]]:
        return [s.to_dict() for s in SKILLS.values()]

    # ---------- 内部 ----------

    def _remember(self, key: tuple[str, str], resp: ChatResponse) -> None:
        self._responses[key] = resp
        while len(self._responses) > self._cache_size:
            self._responses.popitem(last=False)

    def _to_response(self, out: dict[str, Any], thread_id: str, request_id: str, debug: bool) -> ChatResponse:
        route = out.get("route", "fallback")
        evidence = out.get("evidence", {})
        if route in ("recommend", "caveat"):
            ids = out.get("shown", [])
        elif route in ("compare", "detail"):
            ids = out.get("focus", [])
        else:
            ids = []
        cards = []
        for i, pid in enumerate(ids, 1):
            ev, p = evidence.get(pid), self.catalog[pid]
            if ev is None:
                continue
            cards.append(
                ProductCard(
                    ord=i, id=pid, title=p.title, price=ev["verified_price"], in_stock=ev["in_stock"],
                    link=p.deep_link, notes=describe_issues(ev),
                )
            )
        turn = out.get("turn", 0)
        return ChatResponse(
            request_id=request_id,
            thread_id=thread_id,
            turn=turn,
            skill=out.get("skill"),
            skills=out.get("skills_used", []),
            route=route,
            response=out.get("response", ""),
            products=cards,
            notes=out.get("notes", []),
            trace=[e for e in out.get("trace", []) if e.get("turn") == turn] if debug else None,
        )
