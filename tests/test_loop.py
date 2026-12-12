"""主循环（pi / Claude Code 式）：模型可以犯错，循环和钩子要兜住。

ScriptedModel 按预先写好的顺序返回消息，用来模拟大模型的各种行为：
漏传约束、乱调没加载的工具、推荐超预算的商品、编造价格、返回坏 JSON。
"""

import json
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest

from shopping_agent.archive import Caller, recall_context
from shopping_agent.catalog import load_catalog
from shopping_agent.config import load_settings
from shopping_agent.loop import AgentHooks, build_agent
from shopping_agent.model import AssistantMessage, OpenAIModel, ToolCallRequest
from shopping_agent.store import KVStore

SETTINGS = replace(load_settings(), tool_backoff_ms=0)
CATALOG = load_catalog(SETTINGS.catalog_path)


class ScriptedModel:
    name = "scripted"

    def __init__(self, script):
        self.script = list(script)
        self.requests = []

    async def complete(self, req):
        self.requests.append([dict(m) for m in req.messages])  # 存一份当时的快照，之后历史会被清理
        step = self.script.pop(0)
        if isinstance(step, str):
            return AssistantMessage(text=step)
        return AssistantMessage(tool_calls=[ToolCallRequest(f"c{req.step}_{i}", n, a) for i, (n, a) in enumerate(step)])


def run(script, query="想买个500以内的蓝牙耳机，不要小米", **kw):
    model = ScriptedModel(script)
    agent = build_agent(CATALOG, SETTINGS, KVStore(), None, model=model, **kw)
    out = agent.invoke({"user_id": "u", "query": query}, {"configurable": {"thread_id": "t"}})
    return out, model, agent


def tool_results(model, step):
    """第 step 次请求模型时，它能看到的上一步工具结果。"""
    return [m for m in model.requests[step - 1] if m["role"] == "tool"]


STATE = ("update_shopping_state", {"ops": [
    {"op": "set", "field": "category", "value": "蓝牙耳机"},
    {"op": "set", "field": "budget_max", "value": 500},
    {"op": "add", "field": "brands_exclude", "value": ["小米"]},
]})


def test_no_langgraph_dependency():
    import shopping_agent.loop  # noqa: F401
    import shopping_agent.service  # noqa: F401

    assert not any(m == "langgraph" or m.startswith("langgraph.") for m in sys.modules)


def test_tools_before_skill_are_forbidden_and_model_sees_why():
    out, model, _ = run([
        [STATE, ("search_products", {"category": "蓝牙耳机"})],  # 还没 load_skill 就想检索
        "想买哪类商品？",
    ])
    search = next(e for e in out["trace"] if e.get("tool") == "search_products")
    assert search["error_kind"] == "forbidden"
    assert any("not declared by skill None" in m["content"] for m in tool_results(model, 2))  # 拒绝原因回传给模型


def test_pre_tool_use_restores_dropped_hard_constraints():
    out, _, _ = run([
        [STATE, ("load_skill", {"name": "product_discovery"})],
        [("search_products", {"category": "手机", "budget_max": 500, "limit": 5})],  # 品类写错、漏了排除品牌
        "好的",
    ])
    search = next(e for e in out["trace"] if e.get("tool") == "search_products")
    assert search["args"]["category"] == "蓝牙耳机" and search["args"]["brands_exclude"] == ["小米"]
    assert all(CATALOG[p].brand != "小米" and CATALOG[p].category == "蓝牙耳机" for p in out["candidates"])


def test_show_products_gate_rejects_unverified_recommendations():
    out, model, _ = run([
        [STATE, ("load_skill", {"name": "product_recommendation"})],
        [("show_products", {"product_ids": ["E12", "E13", "E01", "E03"]})],  # 超预算、缺货、被排除的小米、一个合格的
        "就这款",
    ])
    assert out["shown"] == ["E03"] and out["route"] == "recommend"
    content = tool_results(model, 3)[-1]["content"]
    assert "华为 FreeBuds 6i｜499 元" in content


def test_stop_hook_rejects_made_up_price_then_model_fixes_it():
    script = [
        [STATE, ("load_skill", {"name": "product_recommendation"})],
        [("show_products", {"product_ids": ["E03"]})],
        "推荐华为 FreeBuds 6i，只要 399 元！",  # 编造价格
        "推荐华为 FreeBuds 6i，499 元。",
    ]
    out, model, _ = run(script)
    assert out["response"] == "推荐华为 FreeBuds 6i，499 元。"
    assert any(e["type"] == "hook" and e["hook"] == "Stop" for e in out["trace"])
    assert model.requests[-1][-1]["name"] == "stop_hook" and "[Stop hook]" in model.requests[-1][-1]["content"]
    assert [m["role"] for m in out["messages"]] == ["user", "assistant"]  # 被打回的版本和反馈都不留在历史里


def test_stop_hook_gives_up_and_uses_safe_template():
    out, _, _ = run([
        [STATE, ("load_skill", {"name": "product_recommendation"})],
        [("show_products", {"product_ids": ["E03"]})],
        "只要 399 元！",
        "真的只要 299 元！",  # 重写了一次还是编造
    ])
    assert "399" not in out["response"] and "299" not in out["response"]
    assert "华为 FreeBuds 6i｜499 元" in out["response"]  # 退回按证据生成的模板


def test_max_steps_ends_with_safe_reply():
    looping = [[("load_skill", {"name": "product_discovery"})]] * 50
    out, model, _ = run(looping)
    assert len(model.requests) == SETTINGS.max_steps
    assert any(e["type"] == "hook" and e["hook"] == "MaxSteps" for e in out["trace"])
    assert out["response"]


def test_model_exception_is_contained():
    class Broken:
        name = "broken"

        async def complete(self, req):
            raise RuntimeError("provider 500")

    agent = build_agent(CATALOG, SETTINGS, KVStore(), None, model=Broken())
    out = agent.invoke({"user_id": "u", "query": "500以内的耳机"}, {"configurable": {"thread_id": "t"}})
    summary = next(e for e in out["trace"] if e["type"] == "turn")
    assert summary["status"] == "error" and "provider 500" in summary["error"] and out["response"]


def test_custom_user_prompt_submit_hook():
    def no_late_night_orders(state, prompt):
        return "现在不接受下单相关的请求" if "下单" in prompt else None

    out, model, _ = run(["不会被调用"], query="帮我下单", agent_hooks=AgentHooks(user_prompt_submit=[no_late_night_orders]))
    assert out["route"] == "guard" and out["response"] == "现在不接受下单相关的请求" and not model.requests


def test_tool_history_is_archived_and_cleared_after_the_turn():
    agent = build_agent(CATALOG, SETTINGS, KVStore(), None)
    out = agent.invoke({"user_id": "u", "query": "想买个500以内的蓝牙耳机"}, {"configurable": {"thread_id": "t"}})
    assert [m["role"] for m in out["messages"]] == ["user", "assistant"]  # 工具调用和结果移出了历史
    ref = out["context"]["tool_history_ref"]
    got = recall_context(agent.archive, Caller(user_id="u", thread_id="t"), ref_id=ref)
    assert "rank_products" in json.dumps(got, ensure_ascii=False)  # 归档里有这一轮的工具调用（太长时只取到后半段）


def test_openai_model_wiring_with_fake_client():
    """不连网：伪造 OpenAI 客户端，检查消息格式、工具 schema、坏 JSON 的处理。"""
    sent = []

    def reply(content=None, calls=()):
        tcs = [SimpleNamespace(id=f"x{i}", function=SimpleNamespace(name=n, arguments=a)) for i, (n, a) in enumerate(calls)]
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=tcs))], usage=None)

    replies = [
        reply(calls=[("update_shopping_state", json.dumps({"ops": [{"op": "set", "field": "category", "value": "手机"}]})),
                     ("load_skill", "{not json")]),
        reply(calls=[("load_skill", json.dumps({"name": "product_discovery"}))]),
        reply(content="预算大概多少？"),
    ]

    class Completions:
        async def create(self, **kw):
            sent.append(kw)
            return replies.pop(0)

    client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
    agent = build_agent(CATALOG, SETTINGS, KVStore(), None, model=OpenAIModel(client=client, model="fake"))
    out = agent.invoke({"user_id": "u", "query": "想换个手机"}, {"configurable": {"thread_id": "t"}})
    assert out["response"] == "预算大概多少？" and out["constraints"]["category"] == "手机"
    assert sent[0]["messages"][0]["role"] == "system" and "load_skill" in sent[0]["messages"][0]["content"]
    # 还没加载 skill：只看得到核心工具（工具也渐进披露）
    assert {t["function"]["name"] for t in sent[0]["tools"]} == {"update_shopping_state", "load_skill", "todo_write"}
    bad = next(m for m in sent[1]["messages"] if m["role"] == "tool" and m["tool_call_id"] == "x1")
    assert bad["content"].startswith("[invalid_args]") and "name" not in bad  # 坏 JSON 作为错误结果回给模型


@pytest.mark.parametrize("q", ["想买个500以内的蓝牙耳机，不要小米", "200以内的机械键盘", "推荐点东西"])
def test_rule_policy_and_loop_are_deterministic(q):
    a = build_agent(CATALOG, SETTINGS, KVStore(), None).invoke({"user_id": "u", "query": q}, {"configurable": {"thread_id": "t"}})
    b = build_agent(CATALOG, SETTINGS, KVStore(), None).invoke({"user_id": "u", "query": q}, {"configurable": {"thread_id": "t"}})
    strip = lambda o: [(e["type"], e.get("tool"), json.dumps(e.get("args"), sort_keys=True)) for e in o["trace"]]  # noqa: E731
    assert (a["response"], strip(a)) == (b["response"], strip(b))


def test_openai_model_does_not_ask_for_brotli():
    """真实 SDK + 模拟服务端：客户端声明支持 br 时服务端就用 brotli 压缩。
    环境里是旧版 brotli 时解压会报 TypeError（实际遇到过），所以 OpenAIModel 不声明 br。"""
    httpx2 = pytest.importorskip("httpx2")
    pytest.importorskip("openai")
    seen = {}

    def handler(request):
        seen["accept-encoding"] = request.headers.get("accept-encoding", "")
        body = {"id": "x", "object": "chat.completion", "created": 0, "model": "m",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "好的"}}]}
        return httpx2.Response(200, json=body)

    m = OpenAIModel(api_key="sk-test", base_url="https://example.invalid/v1", model="m",
                    http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)))
    agent = build_agent(CATALOG, SETTINGS, KVStore(), None, model=m)
    out = agent.invoke({"user_id": "u", "query": "你好"}, {"configurable": {"thread_id": "t"}})
    assert out["response"] == "好的"
    assert "br" not in seen["accept-encoding"].split(", ") and "gzip" in seen["accept-encoding"]



def test_llm_client_survives_sync_invoke_across_turns(monkeypatch):
    """真实 SDK + 本地真实 HTTP 服务（keep-alive）。同步入口每轮一个新事件循环，
    以前第 2 轮会复用上一个循环的连接，报 RuntimeError: Event loop is closed（实际遇到过）。"""
    pytest.importorskip("openai")
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            body = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": "m", "choices": [
                {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "想买哪类商品？"}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    for k in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(k, "127.0.0.1,localhost")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        m = OpenAIModel(api_key="sk-test", base_url=f"http://127.0.0.1:{srv.server_port}/v1", model="m")
        agent = build_agent(CATALOG, SETTINGS, KVStore(), None, model=m)
        for i in range(1, 4):
            out = agent.invoke({"user_id": "u", "query": f"第{i}句"}, {"configurable": {"thread_id": "t"}})
            turn = next(e for e in out["trace"] if e["type"] == "turn" and e["turn"] == i)
            assert turn["status"] == "ok", turn.get("error")
            assert m._client is None  # 这一轮的客户端已在自己的事件循环里关掉，不会留到循环关闭后再被回收
    finally:
        srv.shutdown()


def test_model_category_synonym_is_normalized():
    """大模型把品类写成“耳机”，商品库里叫“蓝牙耳机”。以前检索一直为空，模型反复检索后兜底（实际遇到过）。"""
    out, _, _ = run([
        [("update_shopping_state", {"ops": [{"op": "set", "field": "category", "value": "耳机"},
                                            {"op": "set", "field": "budget_max", "value": 500}]}),
         ("load_skill", {"name": "product_discovery"})],
        [("search_products", {"category": "耳机", "budget_max": 500})],
        "好的",
    ], query="500以内的耳机")
    assert out["constraints"]["category"] == "蓝牙耳机" and out["candidates"]


def test_unknown_category_is_an_error_the_model_can_fix():
    out, model, _ = run([
        [("update_shopping_state", {"ops": [{"op": "set", "field": "category", "value": "电视"}]})],
        [("update_shopping_state", {"ops": [{"op": "set", "field": "category", "value": "手机"}]})],
        "想要什么价位的手机？",
    ], query="看看电视")
    first = tool_results(model, 2)[-1]["content"]
    assert first.startswith("[not_found]") and "蓝牙耳机、手机、跑鞋、机械键盘" in first
    assert out["constraints"]["category"] == "手机"


def test_placeholder_api_key_fails_fast():
    import pytest

    from shopping_agent.cli import check_api_key

    with pytest.raises(SystemExit, match="非 ASCII"):
        check_api_key("你的新key")
    with pytest.raises(SystemExit):
        check_api_key("sk-abc def")
    assert check_api_key("sk-abc123") == "sk-abc123"


# ---------- 第一次大模型评测回流的问题 ----------


def test_llm_detail_by_product_id_is_routed_as_detail():
    """大模型直接对商品 ID 拉详情、不填 focus，以前会被判成 fallback。"""
    agent = build_agent(CATALOG, SETTINGS, KVStore(), None)
    cfg = {"configurable": {"thread_id": "t"}}
    prev = agent.invoke({"user_id": "u", "query": "推荐跑鞋，800以内"}, cfg)
    last = prev["shown"][-1]
    agent.model = ScriptedModel([
        [("update_shopping_state", {"ops": []}), ("load_skill", {"name": "product_profiling"})],
        [("get_product_detail", {"product_id": last}), ("get_price", {"product_id": last})],
        [("load_skill", {"name": "product_filtering"})],
        [("verify_evidence", {"product_id": last, "constraints": {}})],
        "这款的详情如下。",
    ])
    out = agent.invoke({"user_id": "u", "query": "最后一个怎么样"}, cfg)
    assert out["route"] == "detail"


def test_switching_category_drops_previous_category_constraints():
    agent = build_agent(CATALOG, SETTINGS, KVStore(), None)
    cfg = {"configurable": {"thread_id": "t"}}
    agent.invoke({"user_id": "u", "query": "500以内耳机不要小米"}, cfg)
    agent.model = ScriptedModel([[("update_shopping_state", {"ops": [{"op": "set", "field": "category", "value": "跑鞋"}]})], "好的"])
    out = agent.invoke({"user_id": "u", "query": "换个话题，看看跑鞋"}, cfg)
    c = out["constraints"]
    assert c["category"] == "跑鞋" and c.get("brands_exclude") in ([], None) and c.get("budget_max") is None


def test_show_products_tells_model_why_other_category_was_not_shown():
    out, model, _ = run([
        [STATE, ("load_skill", {"name": "product_recommendation"})],
        [("show_products", {"product_ids": ["K04"]})],
        "好的",
    ])
    content = tool_results(model, 3)[-1]["content"]
    assert "未展示" in content and "update_shopping_state 切过去" in content


def test_bare_tools_prompt_does_not_mention_load_skill():
    from shopping_agent.loop import system_prompt

    agent = build_agent(CATALOG, SETTINGS, KVStore(), None, ablate=frozenset({"skills"}))
    assert "load_skill" not in agent.system_prompt and "load_skill" in system_prompt(True)


def test_model_only_sees_tools_of_the_loaded_skill():
    """工具也渐进披露：没加载 skill 时只有 3 个核心工具；加载 product_profiling 后多出它的 3 个工具。"""
    seen = []

    class Recorder(ScriptedModel):
        async def complete(self, req):
            seen.append(sorted(t["function"]["name"] for t in req.tools))
            return await super().complete(req)

    model = Recorder([[("load_skill", {"name": "product_profiling"})], "好的"])
    agent = build_agent(CATALOG, SETTINGS, KVStore(), None, model=model)
    agent.invoke({"user_id": "u", "query": "看看耳机"}, {"configurable": {"thread_id": "t"}})
    assert seen[0] == ["load_skill", "todo_write", "update_shopping_state"]
    assert seen[1] == ["get_price", "get_product_detail", "get_stock", "load_skill", "todo_write", "update_shopping_state"]
    every = build_agent(CATALOG, replace(SETTINGS, tool_exposure="all"), KVStore(), None)
    assert len(every.visible_tools({"skill": None})) == 13


def test_skills_loaded_earlier_in_the_turn_stay_usable():
    """第二版第一次大模型评测：多品类请求在 product_recommendation 下回去检索第二个品类，search_products 被拒，步数用完。
    现在白名单是这一轮加载过的所有 skill 的工具之和。"""
    out, model, _ = run([
        [STATE, ("load_skill", {"name": "product_discovery"})],
        [("load_skill", {"name": "product_recommendation"})],
        [("search_products", {"category": "机械键盘", "budget_max": 300})],
        "好的",
    ])
    assert tool_results(model, 3)[-1]["content"].startswith("[forbidden]") is False
    assert out["skills_used"] == ["product_discovery", "product_recommendation"]
