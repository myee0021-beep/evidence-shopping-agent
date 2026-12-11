"""Skill 选择、State Delta Merge、Retry / Re-plan / Clarify 决策，以及 Bad Case 1 的回归测试。"""

from dataclasses import replace

import pytest
from shopping_agent.store import KVStore

from shopping_agent.catalog import load_catalog
from shopping_agent.config import load_settings
from shopping_agent.loop import build_agent
from shopping_agent.recovery import Action, Situation, decide, should_retry, ToolErrorKind
from shopping_agent.skills import SKILLS, SkillInput, allowed_tools, check_registry, select_skill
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


# ---------- Skill：使用条件和工具依赖 ----------


def x(**kw):
    base = dict(intent="search", category=None, focus=(), refs=(), cheaper=False, has_shown=False)
    return SkillInput(**{**base, **kw})


@pytest.mark.parametrize(
    "inp, skill, reason",
    [
        (x(guard_reason="supplier", category="蓝牙耳机"), "safety_guard", None),
        (x(cheaper=True, has_shown=True, category="蓝牙耳机"), "budget_refine", None),
        (x(cheaper=True, has_shown=False, category="蓝牙耳机"), "product_discovery", None),
        (x(intent="compare", focus=("E01", "E03"), refs=(1, 3), category="蓝牙耳机"), "product_compare", None),
        (x(intent="compare", focus=("E01",), refs=(1, 9), category="蓝牙耳机"), "clarify_need", "unresolved_reference"),
        (x(intent="detail", focus=("E01",), refs=(1,)), "product_detail", None),
        (x(intent="detail", refs=(2,)), "clarify_need", "unresolved_reference"),
        (x(category="手机"), "product_discovery", None),
        (x(), "clarify_need", "missing_category"),
    ],
)
def test_select_skill(inp, skill, reason):
    spec, why = select_skill(inp)
    assert (spec.name, why) == (skill, reason)


def test_six_skills_and_their_tools_are_registered():
    assert list(SKILLS) == [
        "safety_guard", "budget_refine", "product_compare", "product_detail", "product_discovery", "clarify_need",
    ]
    check_registry(set(TOOLS))
    assert SKILLS["product_compare"].tools == ("get_product_detail", "verify_evidence", "compare_products")
    assert "show_products" in SKILLS["product_discovery"].tools and "show_products" not in SKILLS["product_detail"].tools
    assert SKILLS["clarify_need"].tools == () and SKILLS["safety_guard"].tools == ()
    with pytest.raises(ValueError):
        check_registry({"search_products"})


def test_every_tool_call_is_declared_by_its_skill():
    a = agent()
    for q in ("想买个500以内的蓝牙耳机，不要小米", "第一个和第三个对比一下", "第二个怎么样", "有没有更便宜的", "200以内的机械键盘"):
        out = ask(a, q)
        tools = [e for e in out["trace"] if e["type"] == "tool" and e["turn"] == out["turn"]]
        assert all(e["ok"] for e in tools), q
        assert {e["tool"] for e in tools} <= allowed_tools(out["skill"]), (q, out["skill"])
        # 加载 skill 之前只能用两个会话工具
        before_skill = [e for e in tools if e["skill"] is None]
        assert {e["tool"] for e in before_skill} <= {"update_shopping_state", "load_skill"}


# ---------- State Delta Merge ----------


def test_delta_from_parse_only_describes_the_change():
    prev = {"category": "蓝牙耳机", "budget_max": 500, "brands_exclude": ["小米"], "brands_include": [], "features": []}
    d = delta_from_parse(prev, TurnParse(features=["降噪"]))
    assert [o.short() for o in d.ops] == ["add:features=['降噪']"]  # 没有把旧约束抄一遍
    c = apply_delta(prev, d).constraints
    assert c == {**prev, "features": ["降噪"]}
    assert prev["features"] == []  # 纯函数，不改输入


def test_category_switch_resets_old_constraints():
    prev = {"category": "蓝牙耳机", "budget_max": 500, "brands_exclude": ["小米"], "brands_include": [], "features": ["降噪"]}
    c = apply_delta(prev, delta_from_parse(prev, TurnParse(category="跑鞋", budget_max=800))).constraints
    assert c == {"category": "跑鞋", "budget_max": 800, "brands_exclude": [], "brands_include": [], "features": []}


def test_exclude_is_union_include_overrides():
    prev = {"category": "蓝牙耳机", "brands_exclude": ["小米"], "brands_include": [], "features": []}
    c = apply_delta(prev, delta_from_parse(prev, TurnParse(brands_exclude=["苹果"]))).constraints
    assert c["brands_exclude"] == ["小米", "苹果"]
    c = apply_delta(c, delta_from_parse(c, TurnParse(brands_include=["小米"]))).constraints
    assert c["brands_include"] == ["小米"] and c["brands_exclude"] == ["苹果"]  # 指定后不再排除


def test_brand_conflict_newer_wins():
    prev = {"category": "蓝牙耳机", "brands_exclude": [], "brands_include": ["索尼"], "features": []}
    r = apply_delta(prev, delta_from_parse(prev, TurnParse(brands_exclude=["索尼"])))
    assert r.constraints["brands_include"] == [] and r.constraints["brands_exclude"] == ["索尼"]
    assert r.conflicts and "以这次为准" in r.conflicts[0]


def test_budget_conflict_newer_bound_wins():
    prev = {"category": "手机", "budget_min": 3000, "brands_exclude": [], "brands_include": [], "features": []}
    r = apply_delta(prev, StateDelta(ops=[DeltaOp(op="set", field="budget_max", value=2000)]))
    assert "budget_min" not in r.constraints and r.constraints["budget_max"] == 2000 and r.conflicts


def test_unknown_field_rejected():
    with pytest.raises(ValueError):
        apply_delta({}, StateDelta(ops=[DeltaOp(op="set", field="price", value=1)]))


def test_deltas_and_sources_in_trace():
    a = agent()
    ask(a, "想买个500以内的蓝牙耳机，不要小米")
    out = ask(a, "有没有更便宜的")
    u = next(e for e in out["trace"] if e["type"] == "turn" and e["turn"] == out["turn"])
    assert [d["source"] for d in u["deltas"]] == ["user", "relative"]
    assert u["diff"] == {"added": {}, "changed": {}, "removed": []}  # “更便宜”推出来的预算不算用户原话


def test_conflict_told_to_user():
    a = agent()
    ask(a, "只看索尼的耳机")
    out = ask(a, "不要索尼")
    assert out["constraints"]["brands_include"] == []
    assert "以这次为准" in out["response"]
    assert out["route"] in ("recommend", "caveat") and not out["relaxed"]  # 以前会先空检索、再放宽品牌限定


# ---------- Retry / Re-plan / Clarify ----------


def test_should_retry_policy():
    assert should_retry(ToolErrorKind.TIMEOUT, True, 1, 2)
    assert should_retry(ToolErrorKind.UNAVAILABLE, True, 1, 2)
    assert not should_retry(ToolErrorKind.TIMEOUT, True, 2, 2)  # 次数用完
    assert not should_retry(ToolErrorKind.TIMEOUT, False, 1, 2)  # 写操作
    for k in (ToolErrorKind.INVALID_ARGS, ToolErrorKind.NOT_FOUND, ToolErrorKind.FORBIDDEN, ToolErrorKind.INTERNAL):
        assert not should_retry(k, True, 1, 5)


@pytest.mark.parametrize(
    "s, action, reason",
    [
        (Situation(skill="clarify_need", usable=0, candidates=0, clarify_reason="missing_category"), Action.CLARIFY, "missing_category"),
        (Situation(skill="safety_guard", usable=0, candidates=0), Action.GUARD, "probing_intent"),
        (Situation(skill="product_discovery", usable=2, candidates=5), Action.PROCEED, "has_usable_candidates"),
        (Situation(skill="product_discovery", usable=0, candidates=3, next_relaxation="features"), Action.REPLAN, "no_usable_candidate"),
        (Situation(skill="product_discovery", usable=0, candidates=0, next_relaxation="features", replan_count=2), Action.FALLBACK, "no_match_under_hard_constraints"),
        (Situation(skill="product_discovery", usable=0, candidates=0, tool_failures=("unavailable",), next_relaxation="features"), Action.FALLBACK, "service_unavailable"),
        (Situation(skill="budget_refine", usable=0, candidates=0, tool_failures=("timeout",)), Action.FALLBACK, "service_unavailable"),
        (Situation(skill="product_compare", usable=0, candidates=0), Action.PROCEED, "evidence_complete"),
        (Situation(skill="product_detail", usable=0, candidates=0, focus_missing=True, tool_failures=("not_found",)), Action.FALLBACK, "product_not_found"),
        (Situation(skill="product_detail", usable=0, candidates=0, focus_missing=True, tool_failures=("timeout",)), Action.FALLBACK, "service_unavailable"),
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
