"""个人助理入口：按消息分流到场景 Agent（现在只有购物），没命中给通用回复。"""

from fastapi.testclient import TestClient

from agent_harness.router import Route, Router
from personal_agent import build_personal_agent
from shopping_agent.server import create_app
from shopping_agent.service import ShoppingAgent


def test_router_keyword_sticky_and_no_match():
    a = build_personal_agent()
    assert a.chat("u", "t", "想买个500以内的蓝牙耳机")["domain"] == "shopping"
    r = a.chat("u", "t", "第二个怎么样")  # 没有领域关键词：留在上一轮的领域
    assert (r["domain"], r["route_reason"]) == ("shopping", "sticky")
    fresh = a.chat("u", "new", "你好")
    assert fresh["domain"] is None and "挑选和比较商品" in fresh["response"]


def test_router_classifier_fallback():
    shopping = build_personal_agent().router.agent("shopping")
    r = Router([Route("shopping", shopping, ("耳机",))], classify=lambda q, routes: "shopping")
    assert r.route("想给爸妈挑个生日礼物") == ("shopping", "classifier")


def test_assistant_http_endpoint():
    app = create_app(ShoppingAgent())
    app.state.personal = build_personal_agent()
    http = TestClient(app)
    r = http.post("/v1/assistant/chat", json={"user_id": "u", "thread_id": "t", "query": "500以内的蓝牙耳机"}).json()
    assert r["domain"] == "shopping" and r["skill"] == "product_recommendation"
    r = http.post("/v1/assistant/chat", json={"user_id": "u", "thread_id": "x", "query": "你好"}).json()
    assert r["domain"] is None
