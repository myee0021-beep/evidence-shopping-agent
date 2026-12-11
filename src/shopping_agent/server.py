"""HTTP API。平台和前端通过它接入 Agent。

    pip install -e ".[api]"
    python -m shopping_agent.server --port 8000
    curl -s localhost:8000/v1/chat -H 'content-type: application/json' \\
         -d '{"user_id": "u1", "query": "500以内的蓝牙耳机，不要小米"}'

| 方法 | 路径 | 作用 |
| --- | --- | --- |
| POST | /v1/chat | 一轮对话。不传 thread_id 就开新会话；`?debug=true` 返回本轮 trace |
| GET | /v1/threads/{thread_id}?user_id= | 当前结构化状态：约束、上次展示的商品快照、上下文压缩情况 |
| GET | /v1/tools | 5 个 tool 的 function calling schema |
| GET | /v1/skills | 6 个 skill 的使用条件和工具依赖 |
| GET | /healthz | 健康检查 |

请求头 `X-Request-ID`：链路追踪 + 幂等键。不传就由服务端生成，并在响应头里带回。
客户端重试时带同一个值，服务端不会把这一轮执行两次。
"""

from __future__ import annotations

import argparse
import uuid
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request

from .service import ChatRequest, ChatResponse, ShoppingAgent, ThreadAccessError

NOT_FOUND = HTTPException(status_code=404, detail="thread not found")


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
