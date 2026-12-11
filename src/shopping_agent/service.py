"""对外的服务层：把 LangGraph 执行图包成一个有明确输入输出的接口。

接入方式只有一种：**HTTP API**（server.py）。Python SDK（client.py）是 HTTP 的薄封装，
CLI 和单测直接用这里的 ShoppingAgent，走的是同一份逻辑。

    平台 / 前端 --HTTP--> server.py --> ShoppingAgent.achat() --> LangGraph 执行图 --> tools --> 下游服务
    Python 调用方 --> client.py --HTTP--> （同上）

服务层负责执行图之外、但上线必须有的几件事：
- **会话归属**：thread_id 第一次使用时绑定 user_id，别人拿着同一个 thread_id 读写会被拒绝；
- **同一会话串行**：同一个 thread_id 的两个请求同时到达时排队执行。否则两个请求读到同一份
  checkpoint，各自合并完再写回，后写的会覆盖先写的那一轮（丢失更新）；
- **幂等**：客户端重试时带同一个 request_id，服务端直接返回上次的结果，不会把一轮对话执行两次；
- **响应契约**：只返回前端需要的字段（商品卡片、说明、路由），trace 只在 debug 时返回。
"""

from __future__ import annotations

import asyncio
import uuid
from collections import OrderedDict, defaultdict
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from pydantic import BaseModel, Field

from .catalog import Catalog, load_catalog
from .config import Settings, load_settings
from .evidence import describe_issues
from .harness import build_agent
from .skills import SKILLS
from .tools import TOOLS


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
    skill: str | None
    route: str
    response: str
    products: list[ProductCard] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    trace: list[dict[str, Any]] | None = None


class ThreadAccessError(Exception):
    """thread_id 不存在或不属于这个用户。两种情况返回同一个错误，不泄露别人的会话是否存在。"""


class ShoppingAgent:
    def __init__(
        self,
        settings: Settings | None = None,
        catalog: Catalog | None = None,
        store: Any = None,
        checkpointer: Any = None,
        parser: Any = None,
        idempotency_cache_size: int = 1024,
    ):
        self.settings = settings or load_settings()
        self.catalog = catalog or load_catalog(self.settings.catalog_path)
        self.graph = build_agent(
            self.catalog,
            self.settings,
            store or InMemoryStore(),
            checkpointer or InMemorySaver(),
            parser,
        )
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
        return thread_id

    def _config(self, thread_id: str, request_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": thread_id, "request_id": request_id}}

    # ---------- 对话 ----------

    async def achat(self, req: ChatRequest, request_id: str | None = None, debug: bool = False) -> ChatResponse:
        request_id = request_id or uuid.uuid4().hex
        thread_id = self._bind(req.user_id, req.thread_id)
        key = (thread_id, request_id)
        async with self._locks[thread_id]:
            if key in self._responses:  # 客户端重试：同一个 request_id 只执行一次
                return self._responses[key]
            out = await self.graph.ainvoke({"user_id": req.user_id, "query": req.query}, self._config(thread_id, request_id))
            resp = self._to_response(out, thread_id, request_id, debug)
            self._remember(key, resp)
            return resp

    def chat(self, req: ChatRequest, request_id: str | None = None, debug: bool = False) -> ChatResponse:
        """同步版本，给 CLI 和脚本用（单用户，不做并发控制）。"""
        request_id = request_id or uuid.uuid4().hex
        thread_id = self._bind(req.user_id, req.thread_id)
        out = self.graph.invoke({"user_id": req.user_id, "query": req.query}, self._config(thread_id, request_id))
        return self._to_response(out, thread_id, request_id, debug)

    def state(self, user_id: str, thread_id: str) -> dict[str, Any]:
        if self._owners.get(thread_id) != user_id:
            raise ThreadAccessError(thread_id)
        v = self.graph.get_state({"configurable": {"thread_id": thread_id}}).values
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
            route=route,
            response=out.get("response", ""),
            products=cards,
            notes=out.get("notes", []),
            trace=[e for e in out.get("trace", []) if e.get("turn") == turn] if debug else None,
        )
