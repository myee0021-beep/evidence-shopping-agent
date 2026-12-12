"""参考 pi 加的能力：tool 钩子、执行模式、content / data、事件流（SSE）、会话树（日志、分叉、导出）。"""

import asyncio
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from shopping_agent import tracing
from shopping_agent.catalog import load_catalog
from shopping_agent.client import ShoppingAgentClient, ShoppingAgentError
from shopping_agent.config import load_settings
from shopping_agent.server import create_app
from shopping_agent.service import ChatRequest, ForkError, ShoppingAgent, ThreadAccessError
from shopping_agent.sessions import SessionLog, load_dir, to_trajectories
from shopping_agent.tools import TOOLS, ToolContext, ToolHooks, call_tool, skill_allowlist_hook

SETTINGS = replace(load_settings(), tool_backoff_ms=0)
CATALOG = load_catalog(SETTINGS.catalog_path)


# ---------- before_tool_call / after_tool_call ----------


def test_before_hook_blocks_and_runs_after_validation():
    seen = []

    def deny_detail(call):
        seen.append(call.name)
        return "detail service is in maintenance" if call.name == "get_product_detail" else None

    ctx = ToolContext(CATALOG, SETTINGS, ToolHooks(before=[skill_allowlist_hook, deny_detail]))
    r = call_tool("get_product_detail", {"product_id": "E01"}, ctx)
    assert r["error_kind"] == "forbidden" and r["attempts"] == 0 and "maintenance" in r["content"]
    bad = call_tool("compare_products", {"product_ids": ["E01"]}, ctx)
    assert bad["error_kind"] == "invalid_args" and seen == ["get_product_detail"]  # 参数不合法时钩子不会被调用


def test_before_hook_exception_means_no_execution(monkeypatch):
    executed = []
    orig = TOOLS["search_products"].fn
    monkeypatch.setattr(TOOLS["search_products"], "fn", lambda a, c: executed.append(1) or orig(a, c))

    def broken(call):
        raise RuntimeError("policy service down")

    r = call_tool("search_products", {"category": "蓝牙耳机"}, ToolContext(CATALOG, SETTINGS, ToolHooks(before=[broken])))
    assert r["error_kind"] == "forbidden" and not executed


def test_after_hook_can_rewrite_result():
    def hide_seller(call, result):
        if call.name == "get_product_detail" and result["ok"]:
            return {"data": {**result["data"], "seller": "***"}}

    r = call_tool("get_product_detail", {"product_id": "E01"}, ToolContext(CATALOG, SETTINGS, ToolHooks(after=[hide_seller])))
    assert r["data"]["seller"] == "***" and "商家 ***" in r["content"]


def test_custom_hooks_apply_inside_the_agent():
    calls = []

    async def audit(call):  # 协程钩子也可以
        calls.append((call.skill, call.node, call.name))

    agent = ShoppingAgent(SETTINGS, hooks=ToolHooks(before=[skill_allowlist_hook, audit]))
    agent.chat(ChatRequest(user_id="u", query="500以内的蓝牙耳机"))
    assert (None, "step-1", "update_shopping_state") in calls  # 还没加载 skill
    assert ("product_discovery", "step-2", "search_products") in calls
    # 同一步里先 load_skill 再调它的工具：白名单按调用那一刻已加载的 skill 判断
    assert {(c[0], c[2]) for c in calls if c[1] == "step-3"} == {
        ("product_discovery", "load_skill"),
        ("product_profiling", "get_product_detail"), ("product_profiling", "get_price"), ("product_profiling", "get_stock"),
    }
    assert {c[2] for c in calls if c[1] == "step-4"} == {"load_skill", "verify_evidence"}


# ---------- content（给模型）vs data（给代码） ----------


def test_content_for_model_and_data_for_code():
    ctx = ToolContext(CATALOG, SETTINGS)
    r = call_tool("search_products", {"category": "蓝牙耳机", "budget_max": 500}, ctx)
    assert isinstance(r["data"], list) and r["content"].startswith(f"找到 {len(r['data'])} 个候选")
    v = call_tool("verify_evidence", {"product_id": "E12", "constraints": {"budget_max": 500}}, ctx)
    assert "不可推荐（over_budget）" in v["content"] and "price_conflict" in v["content"]
    missing = call_tool("get_product_detail", {"product_id": "NOPE"}, ctx)
    assert missing["content"].startswith("[not_found]")  # 失败也是一条给模型看的 tool 结果


# ---------- execution_mode ----------


def test_sequential_tool_makes_the_batch_sequential(monkeypatch):
    def gather_ms(agent):
        out = agent.agent.invoke({"user_id": "u", "query": "想买个500以内的蓝牙耳机"}, {"configurable": {"thread_id": "t"}})
        return next(e["tools_ms"] for e in out["trace"] if e["type"] == "step" and "get_product_detail" in e["tool_calls"])

    slow = replace(SETTINGS, detail_latency_ms=30)
    parallel = gather_ms(ShoppingAgent(slow))
    monkeypatch.setattr(TOOLS["get_product_detail"], "execution_mode", "sequential")
    sequential = gather_ms(ShoppingAgent(slow))
    assert parallel < 100 and sequential >= 150  # 5 个候选 × 30ms


# ---------- 事件流 ----------


def collect(agent, req):
    async def run():
        return [e async for e in agent.astream(req, request_id="req-ev")]

    return asyncio.run(run())


def test_event_stream_order_and_pairs():
    events = collect(ShoppingAgent(SETTINGS), ChatRequest(user_id="u", query="想买个500以内的蓝牙耳机，不要小米"))
    types = [e["type"] for e in events]
    assert types[0] == "agent_start" and types[-1] == "agent_end"
    assert types.index("message_end") < types.index("agent_end")
    # 每一步：状态 + 加载 discovery | 检索 | 加载 profiling + 5 × (详情、价格、库存) | 加载 filtering + 5 × 核验
    #        | 加载 review_insight + 3 个通过过滤的商品拉评论 | 加载 recommendation + 排序 | 展示 | 回复
    per_step = [2, 1, 16, 6, 4, 2, 1, 0]
    assert types.count("tool_execution_start") == types.count("tool_execution_end") == sum(per_step)
    steps = [e["step"] for e in events if e["type"] == "turn_start"]
    assert steps == list(range(1, 9)) and types.count("turn_end") == 8  # pi：一次模型调用 + 它触发的工具 = 一个 turn
    assert [len(e.get("tool_results") or []) for e in events if e["type"] == "turn_end"] == per_step
    ends = {e["span"]: i for i, e in enumerate(events) if e["type"] == "tool_execution_end"}
    for i, e in enumerate(events):
        if e["type"] == "tool_execution_start":
            assert i < ends[e["span"]]
    assert {e["trace_id"] for e in events} == {"req-ev"}
    detail_step = next(e for e in events if e["type"] == "turn_end" and e["node"] == "step-3")
    assert detail_step["tool_results"] == [True] * 16
    assert events[-1]["response"]["products"][0]["ord"] == 1


def test_no_sink_no_events():
    assert tracing.sink_var.get() is None
    asyncio.run(tracing.emit("anything"))  # 没人订阅时什么都不做


def test_sse_endpoint_and_sdk_stream():
    http = TestClient(create_app(ShoppingAgent(SETTINGS)))
    c = ShoppingAgentClient("http://test", user_id="u1", http_client=http)
    events = list(c.stream("想买个500以内的蓝牙耳机，不要小米"))
    assert events[0]["type"] == "agent_start" and events[-1]["type"] == "agent_end"
    assert c.thread_id == events[-1]["response"]["thread_id"]
    r = c.chat("第一个和第三个对比一下")  # 流式那一轮的状态正常保存
    assert r.turn == 2 and r.skill == "product_comparison"
    other = ShoppingAgentClient("http://test", user_id="mallory", http_client=http)
    with pytest.raises(ShoppingAgentError) as e:
        list(other.stream("第一个", thread_id=c.thread_id))
    assert e.value.status == 404


# ---------- 会话树 ----------


def test_fork_from_an_earlier_turn():
    agent = ShoppingAgent(SETTINGS)
    a = agent.chat(ChatRequest(user_id="u", query="想买个500以内的蓝牙耳机，不要小米", thread_id="main"))
    agent.chat(ChatRequest(user_id="u", query="看看3000以内的手机", thread_id="main"))
    info = agent.fork("u", "main", turn=1)
    new = info["thread_id"]
    assert agent.state("u", new)["constraints"]["category"] == "蓝牙耳机"
    r = agent.chat(ChatRequest(user_id="u", query="第一个和第三个对比一下", thread_id=new))
    assert r.turn == 2 and r.skill == "product_comparison"
    assert [p.id for p in r.products] == [a.products[0].id, a.products[2].id]
    assert agent.state("u", "main")["constraints"]["category"] == "手机"  # 原会话不受影响

    path = agent.log("u", new)
    assert [(e["type"], e.get("turn"), e["thread_id"]) for e in path] == [
        ("session", None, "main"), ("turn", 1, "main"), ("session", None, new), ("turn", 2, new),
    ]
    assert path[2]["forked_from"] == {"thread_id": "main", "turn": 1}
    assert [e["parent_id"] for e in path[1:]] == [e["id"] for e in path[:-1]]  # 一条 parent_id 链


def test_fork_of_a_fork_keeps_ancestry():
    agent = ShoppingAgent(SETTINGS)
    agent.chat(ChatRequest(user_id="u", query="500以内的蓝牙耳机", thread_id="main"))
    first = agent.fork("u", "main", 1)["thread_id"]
    second = agent.fork("u", first, 1)["thread_id"]  # 第 1 轮记在祖先会话 main 里
    assert [e["thread_id"] for e in agent.log("u", second)][:2] == ["main", "main"]


def test_fork_errors():
    agent = ShoppingAgent(SETTINGS)
    agent.chat(ChatRequest(user_id="u", query="500以内的蓝牙耳机", thread_id="main"))
    with pytest.raises(ForkError):
        agent.fork("u", "main", turn=5)
    with pytest.raises(ThreadAccessError):
        agent.fork("mallory", "main", turn=1)
    http = TestClient(create_app(agent))
    assert http.post("/v1/threads/main/fork", json={"user_id": "u", "turn": 5}).status_code == 400
    assert http.post("/v1/threads/main/fork", json={"user_id": "mallory", "turn": 1}).status_code == 404


def test_turn_entry_records_deltas_and_tool_calls():
    agent = ShoppingAgent(SETTINGS)
    agent.chat(ChatRequest(user_id="u", query="想买个500以内的蓝牙耳机，不要小米", thread_id="t"))
    agent.chat(ChatRequest(user_id="u", query="有没有更便宜的", thread_id="t"))
    turn = agent.log("u", "t")[-1]
    assert turn["skills"][0] == "product_discovery" and [d["source"] for d in turn["deltas"]] == ["user", "relative"]
    tools = [t["tool"] for t in turn["tool_calls"]]
    assert tools[:4] == ["update_shopping_state", "update_shopping_state", "load_skill", "search_products"]
    assert all(t["ok"] for t in turn["tool_calls"])


def test_session_log_on_disk_and_trajectory_export(tmp_path):
    agent = ShoppingAgent(SETTINGS, sessions=SessionLog(tmp_path))
    agent.chat(ChatRequest(user_id="u", query="想买个500以内的蓝牙耳机", thread_id="t"))
    agent.chat(ChatRequest(user_id="u", query="第二个怎么样", thread_id="t"))
    agent.fork("u", "t", 1)
    files = sorted(p.name for p in tmp_path.glob("*.jsonl"))
    assert "t.jsonl" in files and len(files) == 2
    trajs = {t["thread_id"]: t for t in to_trajectories(load_dir(tmp_path))}
    assert [t["skills"] for t in trajs["t"]["turns"]][1] == ["product_profiling", "product_filtering", "review_insight"]
    tools = [c["tool"] for c in trajs["t"]["turns"][1]["tool_calls"]]
    assert tools == ["update_shopping_state", "load_skill", "get_product_detail", "get_price", "get_stock",
                     "load_skill", "verify_evidence", "load_skill", "get_reviews"]


def test_log_endpoint():
    http = TestClient(create_app(ShoppingAgent(SETTINGS)))
    tid = http.post("/v1/chat", json={"user_id": "u", "query": "500以内的耳机"}).json()["thread_id"]
    log = http.get(f"/v1/threads/{tid}/log", params={"user_id": "u"}).json()
    assert [e["type"] for e in log] == ["session", "turn"]
    assert http.get(f"/v1/threads/{tid}/log", params={"user_id": "x"}).status_code == 404
