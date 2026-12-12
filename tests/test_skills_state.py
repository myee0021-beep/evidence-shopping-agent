"""Skill 选择、State Delta Merge、Retry / Re-plan / Clarify 决策，以及 Bad Case 1 的回归测试。"""

from dataclasses import replace

import pytest
from shopping_agent.store import KVStore

from shopping_agent.catalog import load_catalog
from shopping_agent.config import load_settings
from shopping_agent.loop import build_agent
from shopping_agent.recovery import Action, Situation, decide, should_retry, ToolErrorKind
from shopping_agent.skills import SKILLS, TaskInput, allowed_tools, check_registry, select_task
from shopping_agent.state_delta import DeltaOp, StateDelta, apply_delta, delta_from_parse
from shopping_agent.tools import TOOLS
from shopping_agent.trace import replay
from shopping_agent.understanding import TurnParse

SETTINGS = replace(load_settings(), tool_backoff_ms=0)
CATALOG = load_catalog(SETTINGS.catalog_path)


def agent(settings=SETTINGS):
    return build_agent(CATALOG, settings, KVStore(), None)


def ask(a, text, thread="t", user="u"):
    return a.invoke({"user_id": user, "query": text}, {"configurable": {"thread_id": thread}})


# ---------- Skill：6 个能力 skill（两层）、工具依赖、任务判断 ----------


def x(**kw):
    base = dict(intent="search", category=None, focus=(), refs=(), cheaper=False, has_shown=False)
    return TaskInput(**{**base, **kw})


@pytest.mark.parametrize(
    "inp, task, reason",
    [
        (x(cheaper=True, has_shown=True, category="蓝牙耳机"), "refine", None),
        (x(cheaper=True, has_shown=False, category="蓝牙耳机"), "discover", None),
        (x(intent="compare", focus=("E01", "E03"), refs=(1, 3), category="蓝牙耳机"), "compare", None),
        (x(intent="compare", focus=("E01",), refs=(1, 9), category="蓝牙耳机"), "clarify", "unresolved_reference"),
        (x(intent="detail", focus=("E01",), refs=(1,)), "detail", None),
        (x(intent="detail", refs=(2,)), "clarify", "unresolved_reference"),
        (x(category="手机"), "discover", None),
        (x(), "clarify", "missing_category"),
    ],
)
def test_select_task(inp, task, reason):
    assert select_task(inp) == (task, reason)


def test_six_skills_in_two_layers_and_their_tools():
    assert list(SKILLS) == [
        "product_discovery", "product_profiling", "review_insight",
        "product_filtering", "product_comparison", "product_recommendation",
    ]
    assert [SKILLS[n].layer for n in SKILLS] == ["信息获取与理解"] * 3 + ["分析与决策"] * 3
    check_registry(set(TOOLS))
    assert SKILLS["product_profiling"].tools == ("get_product_detail", "get_price", "get_stock")
    assert SKILLS["product_filtering"].tools == ("verify_evidence", "filter_by_attributes")
    # 只有推荐能展示商品；对比、过滤、评价都不能
    assert [n for n in SKILLS if "show_products" in SKILLS[n].tools] == ["product_recommendation"]
    with pytest.raises(ValueError):
        check_registry({"search_products"})


def test_every_tool_call_is_declared_by_the_skill_loaded_at_that_moment():
    a = agent()
    for q in ("想买个500以内的蓝牙耳机，不要小米", "第一个和第三个对比一下", "第二个怎么样", "有没有更便宜的", "200以内的机械键盘", "随便看看"):
        out = ask(a, q)
        tools = [e for e in out["trace"] if e["type"] == "tool" and e["turn"] == out["turn"]]
        assert all(e["ok"] for e in tools), (q, [e.get("error") for e in tools if not e["ok"]])
        for e in tools:  # 每次调用都在当时已加载的 skill 的白名单里（同一步里先 load_skill 再调它的工具也算）
            assert e["tool"] in allowed_tools(e["skill"]), (q, e["tool"], e["skill"])


def test_skills_are_loaded_step_by_step_not_all_at_once():
    out = ask(agent(), "想买个500以内的蓝牙耳机，不要小米")
    assert out["skills_used"] == list(SKILLS)[:1] + ["product_profiling", "product_filtering", "review_insight", "product_recommendation"]
    loads = [e["args"]["name"] for e in out["trace"] if e["type"] == "tool" and e["tool"] == "load_skill"]
    assert loads == out["skills_used"]  # 每个 skill 用到时才加载，且只加载一次
    clarify = ask(agent(), "随便看看")
    assert clarify["route"] == "clarify" and clarify["skills_used"] == []  # 信息不够：不加载 skill，直接问


def test_retry_rules():
    assert not should_retry(ToolErrorKind.TIMEOUT, False, 1, 2)  # 写操作
    for k in (ToolErrorKind.INVALID_ARGS, ToolErrorKind.NOT_FOUND, ToolErrorKind.FORBIDDEN, ToolErrorKind.INTERNAL):
        assert not should_retry(k, True, 1, 5)


@pytest.mark.parametrize(
    "s, action, reason",
    [
        (Situation(task="clarify", usable=0, candidates=0, clarify_reason="missing_category"), Action.CLARIFY, "missing_category"),
        (Situation(task="guard", usable=0, candidates=0), Action.GUARD, "probing_intent"),
        (Situation(task="discover", usable=2, candidates=5), Action.PROCEED, "has_usable_candidates"),
        (Situation(task="discover", usable=0, candidates=3, next_relaxation="features"), Action.REPLAN, "no_usable_candidate"),
        (Situation(task="discover", usable=0, candidates=0, next_relaxation="features", replan_count=2), Action.FALLBACK, "no_match_under_hard_constraints"),
        (Situation(task="discover", usable=0, candidates=0, tool_failures=("unavailable",), next_relaxation="features"), Action.FALLBACK, "service_unavailable"),
        (Situation(task="refine", usable=0, candidates=0, tool_failures=("timeout",)), Action.FALLBACK, "service_unavailable"),
        (Situation(task="compare", usable=0, candidates=0), Action.PROCEED, "evidence_complete"),
        (Situation(task="detail", usable=0, candidates=0, focus_missing=True, tool_failures=("not_found",)), Action.FALLBACK, "product_not_found"),
        (Situation(task="detail", usable=0, candidates=0, focus_missing=True, tool_failures=("timeout",)), Action.FALLBACK, "service_unavailable"),
    ],
)
def test_decide(s, action, reason):
    d = decide(s)
    assert (d.action, d.reason) == (action, reason)


def test_bad_case_1_search_outage_is_not_a_replan(monkeypatch):
    """Bad Case 1：搜索服务挂了，以前会放宽“降噪”再搜一次，然后告诉用户“没有符合条件的商品”。"""

    def down(a, ctx):
        raise ConnectionError("search service unavailable")

    monkeypatch.setattr(TOOLS["search_products"], "fn", down)
    out = ask(agent(replace(SETTINGS, tool_retries=2)), "500以内的降噪耳机")
    assert out["route"] == "fallback" and out["fallback_reason"] == "service_unavailable"
    assert out["relaxed"] == [] and out["replan_count"] == 0
    assert "没有找到" not in out["response"] and "暂时不可用" in out["response"]
    search = [e for e in out["trace"] if e.get("tool") == "search_products"]
    assert len(search) == 1 and search[0]["attempts"] == 3  # 网关内重试了 2 次，没有靠重规划“重试”


def test_detail_outage_is_not_a_replan(monkeypatch):
    async def down(a, ctx):
        raise TimeoutError()

    monkeypatch.setattr(TOOLS["get_product_detail"], "fn", down)
    out = ask(agent(), "500以内的降噪耳机")
    assert out["fallback_reason"] == "service_unavailable" and out["relaxed"] == []


def test_genuine_empty_result_still_replans():
    out = ask(agent(), "降噪耳机，300以内")
    assert out["route"] == "recommend" and out["relaxed"] == ["features"]


def test_compact_context_trace_does_not_look_like_an_error():
    out = ask(agent(), "500以内的蓝牙耳机")
    nodes = [e for e in out["trace"] if e["type"] == "node"]
    assert all(e["status"] == "ok" for e in nodes)
    assert "ERROR" not in replay(out["trace"], out["turn"])
