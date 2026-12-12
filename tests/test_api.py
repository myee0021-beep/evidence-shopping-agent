"""HTTP API + SDK：响应契约、会话归属、幂等、同一会话串行、客户端重试。"""

import asyncio
import json
from dataclasses import replace

import httpx
import pytest
from fastapi.testclient import TestClient

from shopping_agent.client import ShoppingAgentClient, ShoppingAgentError
from shopping_agent.config import load_settings
from shopping_agent.server import create_app
from shopping_agent.service import ChatRequest, ShoppingAgent

SETTINGS = replace(load_settings(), tool_backoff_ms=0)


@pytest.fixture
def http():
    return TestClient(create_app(ShoppingAgent(SETTINGS)))


def test_chat_returns_product_cards_and_request_id(http):
    r = http.post("/v1/chat", json={"user_id": "u1", "query": "想买个500以内的蓝牙耳机，不要小米"}, headers={"X-Request-ID": "req-1"})
    assert r.status_code == 200 and r.headers["X-Request-ID"] == "req-1"
    body = r.json()
    assert body["skill"] == "product_recommendation" and body["route"] == "recommend" and body["turn"] == 1
    assert body["skills"][0] == "product_discovery" and "review_insight" in body["skills"]
    assert [p["ord"] for p in body["products"]] == [1, 2, 3]
    assert all(p["price"] <= 500 and p["in_stock"] for p in body["products"])
    assert "trace" not in body  # 只有 debug 才返回 trace


def test_debug_returns_this_turns_trace(http):
    body = http.post("/v1/chat?debug=true", json={"user_id": "u1", "query": "500以内的蓝牙耳机"}).json()
    assert body["trace"] and {e["turn"] for e in body["trace"]} == {1}
    assert {e["trace_id"] for e in body["trace"]} == {body["request_id"]}


def test_sdk_multi_turn_keeps_thread(http):
    c = ShoppingAgentClient("http://test", user_id="u1", http_client=http)
    first = c.chat("想买个500以内的蓝牙耳机，不要小米")
    r = c.chat("第一个和第三个对比一下")
    assert r.thread_id == first.thread_id and r.turn == 2
    assert r.skill == "product_comparison" and [p.id for p in r.products] == [first.products[0].id, first.products[2].id]
    st = c.state()
    assert st["constraints"]["brands_exclude"] == ["小米"] and st["turn"] == 2


def test_thread_belongs_to_its_user(http):
    tid = http.post("/v1/chat", json={"user_id": "alice", "query": "500以内的耳机"}).json()["thread_id"]
    r = http.post("/v1/chat", json={"user_id": "mallory", "query": "第一个怎么样", "thread_id": tid})
    assert r.status_code == 404
    assert http.get(f"/v1/threads/{tid}", params={"user_id": "mallory"}).status_code == 404
    # 不存在的会话也是同一个 404，不泄露别人的 thread_id 是否存在
    assert http.get("/v1/threads/nope", params={"user_id": "mallory"}).json() == {"detail": "thread not found"}


def test_same_request_id_is_executed_once(http):
    body = {"user_id": "u1", "query": "500以内的蓝牙耳机"}
    a = http.post("/v1/chat", json=body, headers={"X-Request-ID": "retry-me"}).json()
    b = http.post("/v1/chat", json={**body, "thread_id": a["thread_id"]}, headers={"X-Request-ID": "retry-me"}).json()
    assert a == b
    assert http.get(f"/v1/threads/{a['thread_id']}", params={"user_id": "u1"}).json()["turn"] == 1


def test_validation_errors(http):
    assert http.post("/v1/chat", json={"user_id": "u1", "query": ""}).status_code == 422
    assert http.post("/v1/chat", json={"query": "耳机"}).status_code == 422


def test_tools_and_skills_endpoints(http):
    tools = [t["function"]["name"] for t in http.get("/v1/tools").json()]
    assert tools == [
        "search_products", "filter_by_attributes", "get_product_detail", "get_price", "get_stock", "get_reviews",
        "verify_evidence", "compare_products", "rank_products",  # 商品工具（9 个原子能力）
        "update_shopping_state", "show_products",  # 购物的会话工具
        "load_skill", "todo_write",  # 通用 harness 提供的核心工具
    ]
    skills = http.get("/v1/skills").json()
    assert [s["name"] for s in skills] == [
        "product_discovery", "product_profiling", "review_insight", "product_filtering", "product_comparison", "product_recommendation",
    ] and skills[0]["layer"] == "信息获取与理解"


def test_concurrent_requests_on_one_thread_are_serialized():
    """不加锁时两个请求读到同一份 checkpoint，后写的覆盖先写的，“不要小米”这一轮整个丢掉。"""
    agent = ShoppingAgent(replace(SETTINGS, detail_latency_ms=20))

    async def main():
        await agent.achat(ChatRequest(user_id="u", query="看看耳机", thread_id="t"))
        return await asyncio.gather(
            agent.achat(ChatRequest(user_id="u", query="500以内", thread_id="t")),
            agent.achat(ChatRequest(user_id="u", query="不要小米", thread_id="t")),
        )

    a, b = asyncio.run(main())
    assert sorted([a.turn, b.turn]) == [2, 3]
    c = agent.state("u", "t")["constraints"]
    assert c["budget_max"] == 500 and c["brands_exclude"] == ["小米"]


def test_client_retries_5xx_with_same_request_id():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers["x-request-id"])
        if len(seen) == 1:
            return httpx.Response(503, json={"detail": "busy"})
        body = json.loads(request.content)
        return httpx.Response(
            200,
            json={"request_id": seen[-1], "thread_id": "t1", "turn": 1, "skill": None, "route": "clarify",
                  "response": "想买哪类商品？", "products": [], "notes": [], "user": body["user_id"]},
        )

    http = httpx.Client(base_url="http://test", transport=httpx.MockTransport(handler))
    c = ShoppingAgentClient("http://test", user_id="u1", http_client=http, backoff_s=0)
    r = c.chat("你好")
    assert r.route == "clarify" and len(seen) == 2 and seen[0] == seen[1]


def test_client_does_not_retry_4xx():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(404, json={"detail": "thread not found"})

    c = ShoppingAgentClient("http://test", "u1", http_client=httpx.Client(base_url="http://test", transport=httpx.MockTransport(handler)))
    with pytest.raises(ShoppingAgentError) as e:
        c.state("t1")
    assert e.value.status == 404 and len(calls) == 1
