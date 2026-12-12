"""HTTP API。平台和前端通过它接入 Agent。

    pip install -e ".[api]"
    python -m shopping_agent.server --port 8000
    curl -s localhost:8000/v1/chat -H 'content-type: application/json' \\
         -d '{"user_id": "u1", "query": "500以内的蓝牙耳机，不要小米"}'

| 方法 | 路径 | 作用 |
| --- | --- | --- |
| POST | /v1/chat | 一轮对话。不传 thread_id 就开新会话；`?debug=true` 返回本轮 trace |
| POST | /v1/chat/stream | 同上，但以 SSE 实时推事件：agent_start、node_start/end、tool_execution_start/end、message_end、agent_end |
| POST | /v1/threads/{thread_id}/fork | 从第 N 轮分出一个新会话（原会话不变） |
| GET | /v1/threads/{thread_id}/log?user_id= | 会话日志（JSONL 记录，带 id / parent_id，跨分叉点的完整路径） |
| GET | /v1/threads/{thread_id}?user_id= | 当前结构化状态：约束、上次展示的商品快照、上下文压缩情况 |
| GET | /v1/tools | 5 个 tool 的 function calling schema |
| GET | /v1/skills | 6 个 skill 的使用条件和工具依赖 |
| POST | /v1/assistant/chat | 个人助理入口：按消息分流到购物 / 截止日期 Agent |
| GET | /v1/assistant/proactive?user_id= | 主动提醒（定时任务调用） |
| GET | /healthz | 健康检查 |

请求头 `X-Request-ID`：链路追踪 + 幂等键。不传就由服务端生成，并在响应头里带回。
客户端重试时带同一个值，服务端不会把这一轮执行两次。
"""

from __future__ import annotations

import argparse
import json
import uuid
from typing import Any, AsyncIterator

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .service import ChatRequest, ChatResponse, ForkError, ShoppingAgent, ThreadAccessError

NOT_FOUND = HTTPException(status_code=404, detail="thread not found")


class ForkRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=64)
    turn: int = Field(ge=1)


async def _sse(events: AsyncIterator[dict[str, Any]]) -> AsyncIterator[str]:
    async for e in events:
        yield f"event: {e['type']}\ndata: {json.dumps(e, ensure_ascii=False, default=str)}\n\n"



class AssistantRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=64)
    thread_id: str = Field(min_length=1, max_length=64)
    query: str = Field(min_length=1, max_length=500)

def create_app(agent: ShoppingAgent | None = None) -> FastAPI:
    app = FastAPI(title="Evidence-grounded Shopping Agent", version="0.2.0")
    app.state.agent = agent or ShoppingAgent()

    @app.middleware("http")
    async def request_id(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex
        request.state.request_id = rid
        response = await call_next(request)
        response.headers["X-Request-ID"] = rid
        return response

    @app.post("/v1/chat", response_model=ChatResponse, response_model_exclude_none=True)
    async def chat(req: ChatRequest, request: Request, debug: bool = Query(False)) -> ChatResponse:
        try:
            return await app.state.agent.achat(req, request_id=request.state.request_id, debug=debug)
        except ThreadAccessError:
            raise NOT_FOUND from None

    @app.post("/v1/chat/stream")
    async def chat_stream(req: ChatRequest, request: Request) -> StreamingResponse:
        agent: ShoppingAgent = app.state.agent
        try:
            agent._bind(req.user_id, req.thread_id)  # 404 要在开始推流之前返回
        except ThreadAccessError:
            raise NOT_FOUND from None
        events = agent.astream(req, request_id=request.state.request_id)
        return StreamingResponse(_sse(events), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    @app.post("/v1/threads/{thread_id}/fork")
    async def fork(thread_id: str, body: ForkRequest) -> dict[str, Any]:
        try:
            return app.state.agent.fork(body.user_id, thread_id, body.turn)
        except ThreadAccessError:
            raise NOT_FOUND from None
        except ForkError as e:
            raise HTTPException(status_code=400, detail=str(e)) from None

    @app.get("/v1/threads/{thread_id}/log")
    async def thread_log(thread_id: str, user_id: str = Query(..., min_length=1), full_path: bool = True) -> list[dict[str, Any]]:
        try:
            return app.state.agent.log(user_id, thread_id, full_path)
        except ThreadAccessError:
            raise NOT_FOUND from None

    @app.get("/v1/threads/{thread_id}")
    async def thread_state(thread_id: str, user_id: str = Query(..., min_length=1)) -> dict[str, Any]:
        try:
            return app.state.agent.state(user_id, thread_id)
        except ThreadAccessError:
            raise NOT_FOUND from None

    @app.get("/v1/tools")
    async def tools() -> list[dict[str, Any]]:
        return ShoppingAgent.tools()

    @app.get("/v1/skills")
    async def skills() -> list[dict[str, Any]]:
        return ShoppingAgent.skills()

    # ---------- 个人助理入口：按消息分流到购物 / 截止日期（共用同一个 harness） ----------

    def personal():
        if getattr(app.state, "personal", None) is None:
            from personal_agent import build_personal_agent

            app.state.personal = build_personal_agent()
        return app.state.personal

    @app.post("/v1/assistant/chat")
    async def assistant_chat(req: AssistantRequest, request: Request) -> dict[str, Any]:
        r = await personal().achat(req.user_id, req.thread_id, req.query, request.state.request_id)
        return {"domain": r["domain"], "route_reason": r["route_reason"], "response": r["response"],
                "skill": r["state"].get("skill"), "turn": r["state"].get("turn")}

    @app.get("/v1/assistant/proactive")
    async def assistant_proactive(user_id: str = Query(..., min_length=1)) -> list[dict[str, str]]:
        return personal().proactive(user_id)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    return app


def main() -> None:
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    uvicorn.run(create_app(), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
