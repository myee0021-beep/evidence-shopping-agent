"""分流 + 第二个领域模块：同一个 harness 跑购物和截止日期两个 Agent。"""

from datetime import date

from fastapi.testclient import TestClient

from agent_harness.router import Route, Router
from agent_harness.store import KVStore
from deadline_agent import DeadlineAgent
from personal_agent import build_personal_agent
from shopping_agent.server import create_app
from shopping_agent.service import ShoppingAgent

TODAY = date(2027, 1, 20)


def pa():
    return build_personal_agent(today=lambda: TODAY)


def test_router_keyword_sticky_and_no_match():
    a = pa()
    assert a.chat("u", "t", "想买个500以内的蓝牙耳机")["domain"] == "shopping"
    r = a.chat("u", "t", "第二个怎么样")  # 没有领域关键词：留在上一轮的领域
    assert (r["domain"], r["route_reason"]) == ("shopping", "sticky")
    assert a.chat("u", "t", "ICLR 投稿 2027-01-30 截止")["domain"] == "deadline"
    fresh = a.chat("u", "new", "你好")
    assert fresh["domain"] is None and "截止日期" in fresh["response"]


def test_router_classifier_fallback():
    agent = DeadlineAgent(today=lambda: TODAY)
    r = Router([Route("deadline", agent, ("截止",))], classify=lambda q, routes: "deadline")
    assert r.route("这周有啥要交的") == ("deadline", "classifier")


def test_deadline_add_list_and_confirmed_remove():
    a = pa()
    assert "截止 2027-01-30" in a.chat("u", "t", "ICLR 投稿 2027-01-30 截止")["response"]
    assert "2027-02-15" in a.chat("u", "t", "帮我记一下 毕业论文初稿 2月15号截止")["response"]
    listed = a.chat("u", "t", "最近有哪些截止")["response"]
    assert listed.index("ICLR") < listed.index("毕业论文") and "还剩 10 天" in listed
    ask = a.chat("u", "t", "删掉 ICLR")
    assert "回复“确认”" in ask["response"]
    assert "ICLR" in a.chat("u", "t", "最近有哪些截止")["response"]  # 没确认，不删
    a.chat("u", "t", "删掉 ICLR")
    assert a.chat("u", "t", "确认")["response"] == "已删除：ICLR 投稿"
    assert "ICLR" not in a.chat("u", "t", "最近有哪些截止")["response"]


def test_deadline_tools_need_the_skill_first():
    a = DeadlineAgent(today=lambda: TODAY)
    out = a.invoke({"user_id": "u", "query": "ICLR 投稿 2027-01-30 截止"}, {"configurable": {"thread_id": "t"}})
    steps = [e["tool_calls"] for e in out["trace"] if e["type"] == "step"]
    assert steps[:2] == [["load_skill"], ["add_deadline"]]  # 加载 skill 和用它的工具分两步


def test_proactive_reminders_across_domains():
    store = KVStore()
    a = build_personal_agent(store=store, today=lambda: TODAY)
    a.chat("u", "t", "ICLR 投稿 2027-01-25 截止")
    a.chat("u", "t", "毕业论文初稿 2027-03-01 截止")
    assert a.proactive("u") == [{"domain": "deadline", "text": "「ICLR 投稿」2027-01-25 截止，还剩 5 天"}]
    assert a.proactive("someone-else") == []


def test_assistant_http_endpoints():
    app = create_app(ShoppingAgent())
    app.state.personal = pa()
    http = TestClient(app)
    r = http.post("/v1/assistant/chat", json={"user_id": "u", "thread_id": "t", "query": "500以内的蓝牙耳机"}).json()
    assert r["domain"] == "shopping" and r["skill"] == "product_recommendation"
    r = http.post("/v1/assistant/chat", json={"user_id": "u", "thread_id": "t", "query": "ICLR 投稿 2027-01-22 截止"}).json()
    assert r["domain"] == "deadline"
    assert http.get("/v1/assistant/proactive", params={"user_id": "u"}).json()[0]["domain"] == "deadline"
