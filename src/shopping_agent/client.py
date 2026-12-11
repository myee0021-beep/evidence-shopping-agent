"""Python SDK：HTTP API 的薄封装。

    from shopping_agent.client import ShoppingAgentClient

    with ShoppingAgentClient("http://localhost:8000", user_id="u1") as c:
        r = c.chat("500以内的蓝牙耳机，不要小米")   # 第一次调用开新会话，之后自动沿用 thread_id
        for p in r.products:
            print(p.ord, p.title, p.price)
        r = c.chat("第一个和第三个对比一下")
        print(c.state())                           # 当前约束和展示快照

        for e in c.stream("有没有更便宜的"):         # SSE：边执行边收事件
            print(e["type"], e.get("tool", ""))

        c.fork(turn=1)                             # 从第 1 轮分出新会话，之后的 chat 走新会话
        print(c.log())                             # 完整路径上的会话日志

重试策略（POST /v1/chat 不是天然幂等的，重试要小心）：
- 每次 chat 生成一个 request_id，重试时复用它，服务端按 (thread_id, request_id) 去重；
- 只重试连接失败、读超时、502 / 503 / 504，指数退避；
- 4xx 不重试：参数错了、会话不属于你，重试结果一样。
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Any, Iterator

import httpx

from .service import ChatResponse

RETRY_STATUS = {502, 503, 504}


class ShoppingAgentError(Exception):
    def __init__(self, status: int, detail: Any):
        super().__init__(f"HTTP {status}: {detail}")
        self.status, self.detail = status, detail


class ShoppingAgentClient:
    def __init__(
        self,
        base_url: str,
        user_id: str,
        timeout: float = 10.0,
        retries: int = 2,
        backoff_s: float = 0.2,
        http_client: httpx.Client | None = None,
    ):
        self.user_id = user_id
        self.thread_id: str | None = None
        self.retries, self.backoff_s = retries, backoff_s
        self._http = http_client or httpx.Client(base_url=base_url, timeout=timeout)

    def __enter__(self) -> ShoppingAgentClient:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def close(self) -> None:
        self._http.close()

    def new_thread(self) -> None:
        self.thread_id = None

    def chat(self, query: str, thread_id: str | None = None, debug: bool = False) -> ChatResponse:
        body = {"user_id": self.user_id, "query": query, "thread_id": thread_id or self.thread_id}
        rid = uuid.uuid4().hex  # 重试复用同一个 request_id
        data = self._request("POST", "/v1/chat", json=body, params={"debug": debug}, headers={"X-Request-ID": rid})
        resp = ChatResponse(**data)
        self.thread_id = resp.thread_id
        return resp

    def state(self, thread_id: str | None = None) -> dict[str, Any]:
        tid = thread_id or self.thread_id
        if tid is None:
            raise ValueError("no thread yet: call chat() first")
        return self._request("GET", f"/v1/threads/{tid}", params={"user_id": self.user_id})

    def stream(self, query: str, thread_id: str | None = None) -> Iterator[dict[str, Any]]:
        """POST /v1/chat/stream，逐条产出事件。流式请求不自动重试（已经推出去的事件收不回来）。"""
        body = {"user_id": self.user_id, "query": query, "thread_id": thread_id or self.thread_id}
        with self._http.stream("POST", "/v1/chat/stream", json=body, headers={"X-Request-ID": uuid.uuid4().hex}) as r:
            if r.is_error:
                r.read()
                raise ShoppingAgentError(r.status_code, r.json().get("detail"))
            for line in r.iter_lines():
                if line.startswith("data: "):
                    event = json.loads(line[len("data: "):])
                    if event["type"] == "agent_end":
                        self.thread_id = event["response"]["thread_id"]
                    yield event

    def fork(self, turn: int, thread_id: str | None = None, switch: bool = True) -> dict[str, Any]:
        tid = thread_id or self.thread_id
        if tid is None:
            raise ValueError("no thread yet: call chat() first")
        info = self._request("POST", f"/v1/threads/{tid}/fork", json={"user_id": self.user_id, "turn": turn})
        if switch:
            self.thread_id = info["thread_id"]
        return info

    def log(self, thread_id: str | None = None, full_path: bool = True) -> list[dict[str, Any]]:
        tid = thread_id or self.thread_id
        if tid is None:
            raise ValueError("no thread yet: call chat() first")
        return self._request("GET", f"/v1/threads/{tid}/log", params={"user_id": self.user_id, "full_path": full_path})

    def tools(self) -> list[dict[str, Any]]:
        return self._request("GET", "/v1/tools")

    def skills(self) -> list[dict[str, Any]]:
        return self._request("GET", "/v1/skills")

    def _request(self, method: str, path: str, **kw: Any) -> Any:
        for attempt in range(self.retries + 1):
            try:
                r = self._http.request(method, path, **kw)
            except (httpx.ConnectError, httpx.ReadTimeout):
                if attempt == self.retries:
                    raise
            else:
                if r.status_code not in RETRY_STATUS or attempt == self.retries:
                    if r.is_error:
                        detail = r.json().get("detail") if r.headers.get("content-type", "").startswith("application/json") else r.text
                        raise ShoppingAgentError(r.status_code, detail)
                    return r.json()
            time.sleep(self.backoff_s * (2**attempt))
        raise AssertionError("unreachable")
