"""入口分流：一个对话入口（网页端），按消息内容分给不同的领域 Agent。

    用户 -> PersonalAgent.achat() -> Router.route() -> 购物 Agent / 截止日期 Agent / 通用回复
                                                    （都跑在同一个 harness 上）

路由规则（按顺序）：
1. 关键词：命中哪个领域的关键词多就去哪个；
2. 粘性：没命中任何领域、但这个会话上一轮在某个领域（“第二个怎么样”“确认”），就留在那个领域；
3. 分类器（可选）：比如让大模型从领域描述里选一个；
4. 都不行：通用回复，说明能做什么。

主动推荐（proactive）：定时任务调用 PersonalAgent.proactive(user_id)，每个领域 Agent 有 proactive() 就问一遍，
不需要用户先开口（比如“ICLR 投稿还剩 3 天”）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from .loop import Agent


@dataclass
class Route:
    name: str
    agent: Agent
    keywords: tuple[str, ...]
    description: str = ""


@dataclass
class Router:
    routes: list[Route]
    classify: Callable[[str, list[Route]], str | None] | None = None

    def route(self, query: str, last: str | None = None) -> tuple[str | None, str]:
        low = query.lower()
        scores = {r.name: sum(k in low for k in r.keywords) for r in self.routes}
        best = max(scores, key=lambda k: scores[k]) if scores else None
        if best is not None and scores[best] > 0:
            return best, "keyword"
        if last is not None:
            return last, "sticky"
        if self.classify is not None:
            name = self.classify(query, self.routes)
            if name in scores:
                return name, "classifier"
        return None, "no_match"

    def agent(self, name: str) -> Agent:
        return next(r.agent for r in self.routes if r.name == name)


@dataclass
class PersonalAgent:
    router: Router
    general_reply: str = "我可以帮你挑选和比较商品，或者记录、提醒截止日期。想做哪件事？"
    _last: dict[str, str] = field(default_factory=dict)

    async def achat(self, user_id: str, thread_id: str, query: str, request_id: str | None = None) -> dict[str, Any]:
        name, reason = self.router.route(query, self._last.get(thread_id))
        if name is None:
            return {"domain": None, "route_reason": reason, "response": self.general_reply, "state": {}}
        self._last[thread_id] = name
        state = await self.router.agent(name).ainvoke(
            {"user_id": user_id, "query": query}, {"configurable": {"thread_id": thread_id, "request_id": request_id}}
        )
        return {"domain": name, "route_reason": reason, "response": state["response"], "state": state}

    def chat(self, user_id: str, thread_id: str, query: str) -> dict[str, Any]:
        from .tracing import run_sync

        return run_sync(self.achat(user_id, thread_id, query))

    def proactive(self, user_id: str) -> list[dict[str, str]]:
        out = []
        for r in self.router.routes:
            fn = getattr(r.agent, "proactive", None)
            if fn is not None:
                out += [{"domain": r.name, "text": t} for t in fn(user_id)]
        return out
