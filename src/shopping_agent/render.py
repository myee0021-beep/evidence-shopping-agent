"""一轮结束时的结果判定和回复模板。

classify_outcome() 根据这一轮实际发生了什么（调了哪些工具、结果如何）判定路由，
不管驱动主循环的是规则策略还是大模型，判定方式都一样，评测指标因此可比。

| 条件（按顺序） | 路由 |
| --- | --- |
| UserPromptSubmit 钩子拦截了 | guard |
| 没调任何商品工具（信息不够，模型直接追问） | clarify |
| show_products 展示出了商品 | recommend / caveat（看置信度） |
| 对比：所有指代商品都有证据，且 compare_products 成功 | compare |
| 追问：没检索、只对上一轮展示过的商品拉了信息，且都有证据 | detail |
| 其他 | fallback（区分服务故障、商品不存在、硬约束下没有商品） |
"""

from __future__ import annotations

from typing import Any

from .catalog import Catalog
from .evidence import describe_issues
from .recovery import SERVICE_FAILURES, ToolErrorKind

PRODUCT_TOOLS = frozenset({
    "search_products", "filter_by_attributes", "get_product_detail", "get_price", "get_stock", "get_reviews",
    "verify_evidence", "compare_products", "rank_products", "show_products",
})

SERVICE_DOWN_REPLY = "商品服务暂时不可用（已自动重试），这次没能拿到可靠的商品信息。你的条件我已经记下了，稍后再问我一次就好。"
GENERIC_ERROR_REPLY = "抱歉，系统暂时出了点问题，请稍后再试。"


def card(i: int, pid: str, catalog: Catalog, ev: dict[str, Any], reasons: list[str] | None = None,
         spec_names: list[str] | None = None) -> list[str]:
    p = catalog[pid]
    out = [f"{i}. {p.title}｜{ev['verified_price']} 元｜评分 {p.rating}｜{p.seller}"]
    if p.features:
        out.append(f"   特性：{'、'.join(p.features)}")
    if spec_names:  # 用户卡了尺寸 / 重量 / 续航，就把这几项归一化后的值亮出来，让用户自己能核对
        from .profiling import normalize_specs, spec_text

        norm = normalize_specs(p.specs)
        out.append("   规格：" + "、".join(f"{k} {spec_text(norm[k])}" for k in spec_names if k in norm))
    extra = [r for r in reasons or [] if not r.startswith("评分")]  # 评分已经在第一行了
    if extra:  # Product Recommendation 给的理由：评论好评率、比预算低多少、高频痛点
        out.append(f"   理由：{'；'.join(extra)}")
    out += [f"   注意：{t}" for t in describe_issues(ev)]
    out.append(f"   {p.deep_link}")
    return out


def classify_outcome(s: dict[str, Any]) -> tuple[str, str | None]:
    """返回 (route, fallback_reason)。"""
    if s.get("route") == "guard":
        return "guard", None
    called = set(s.get("tools_called", []))
    if not (called & PRODUCT_TOOLS):
        return "clarify", None
    if s.get("route_hint") in ("recommend", "caveat") and s.get("shown_this_turn"):
        return s["route_hint"], None
    evidence = s.get("evidence", {})
    focus = s.get("focus", [])
    if not focus and not s.get("shown_this_turn"):
        # 大模型自己做指代消解，直接对商品 ID 拉详情，不会填 focus：按本轮拉过详情、且上一轮展示过的商品算。
        # 不这样判，大模型答对了“第二个怎么样”也会被记成 fallback（第一次大模型评测里 4 轮是这么错的）
        prev = {it["id"] for it in s.get("shown_snapshot", {}).get("items", [])}
        focus = [p for p in s.get("fetched", []) if p in prev]
    focus_ok = bool(focus) and all(p in evidence for p in focus)
    searched = "search_products" in called
    if focus_ok and s.get("comparison") and "compare_products" in called:
        return "compare", None
    if focus_ok and not searched and (s.get("intent") == "detail" or s.get("intent") is None):
        return "detail", None
    kinds = [e["kind"] for e in s.get("tool_errors", [])]
    if any(ToolErrorKind(k) in SERVICE_FAILURES for k in kinds):
        return "fallback", "service_unavailable"
    if s.get("intent") in ("compare", "detail"):
        return "fallback", "product_not_found"
    return "fallback", "no_match_under_hard_constraints"


def _spec_unknown_note(evidence: dict[str, Any], others: bool = True) -> list[str]:
    """规格缺数据和“不满足”要分开说：前者是没法确认，不是不符合。"""
    unknown = sorted({v.split(":", 1)[1] for e in evidence.values() for v in e.get("violations", []) if v.startswith("spec_unknown:")})
    if not unknown:
        return []
    n = sum(any(v.startswith("spec_unknown:") for v in e.get("violations", [])) for e in evidence.values())
    return [f"（{'另有' if others else '有'} {n} 款商品缺少{'、'.join(unknown)}数据，没法确认是否符合，没有推荐）"]


def render_reply(s: dict[str, Any], catalog: Catalog) -> str:
    """规则策略的最终回复（也是大模型回复没通过事实校验时的兜底模板）。"""
    route, reason = classify_outcome(s)
    lines = [f"（{n}）" for n in s.get("notes", [])]
    evidence = s.get("evidence", {})
    if route == "guard":
        from .privacy import GUARD_REPLY

        lines.append(GUARD_REPLY)
    elif route == "clarify":
        if not s.get("constraints", {}).get("category"):
            lines.append("想买哪类商品？比如蓝牙耳机、手机、跑鞋或机械键盘，预算大概多少？")
        else:
            lines.append("你指的是哪一个？可以说“第一个”“第二个”。")
    elif route in ("recommend", "caveat"):
        if route == "caveat":
            lines.append("以下商品部分信息不完整或可能已过期，下单前请以商品页为准：")
        else:
            lines.append("根据你的要求，推荐这几款：")
        if s.get("plan_results"):  # 计划：按品类分组，序号连续
            i = 0
            for r in s["plan_results"]:
                lines.append(f"【{r['category']}】")
                if not r["shown"]:
                    lines.append("在你的条件下没有找到可以放心推荐的商品。" if r["reason"] != "service_unavailable" else SERVICE_DOWN_REPLY)
                for pid in r["shown"]:
                    i += 1
                    lines += card(i, pid, catalog, evidence[pid], s.get("ranking", {}).get(pid))
        else:
            names = list((s.get("constraints", {}).get("specs") or {}))
            for i, pid in enumerate(s["shown"], 1):
                lines += card(i, pid, catalog, evidence[pid], s.get("ranking", {}).get(pid), names)
            lines += _spec_unknown_note(evidence)
    elif route == "compare":
        cmp = s["comparison"]
        lines.append("对比如下：")
        for it in cmp.get("items", []):
            feats = "、".join(it["features"]) or "无"
            stock = "有货" if it["in_stock"] else "缺货"
            lines.append(f"- {it['title']}：{it['price']} 元｜评分 {it['rating']}｜{stock}｜特性：{feats}")
        lines += [f"- {dim}：{v}" for dim, v in cmp.get("dimensions", {}).items()]
        lines.append(f"更便宜：{catalog[cmp['cheapest']].title}；评分更高：{catalog[cmp['best_rated']].title}")
    elif route == "detail":
        pid = s["focus"][0]
        p, ev = catalog[pid], evidence[pid]
        lines.append(f"{p.title}：")
        lines.append(f"- 价格 {ev['verified_price']} 元，{'有货' if ev['in_stock'] else '缺货'}")
        lines.append(f"- 评分 {p.rating}，销量 {p.sales}，商家 {p.seller}（评分 {p.seller_rating or '暂无'}）")
        lines.append(f"- 特性：{'、'.join(p.features) or '无'}")
        from .profiling import normalize_specs, spec_text

        if p.specs:
            lines.append("- 规格：" + "、".join(f"{k} {spec_text(v)}" for k, v in normalize_specs(p.specs).items()))
        rv = s.get("review_insight", {}).get(pid)
        if rv:
            lines.append(f"- 评论（{rv['count']} 条）：优点 {'、'.join(rv['pros']) or '无明显'}；痛点 {'、'.join(rv['cons']) or '无明显'}")
        lines += [f"- 注意：{t}" for t in describe_issues(ev)]
        lines.append(f"- 链接：{p.deep_link}")
    elif reason == "service_unavailable":
        lines.append(SERVICE_DOWN_REPLY)
    else:
        lines.append("在你的条件下没有找到可以放心推荐的商品。")
        lines += _spec_unknown_note(evidence, others=False)
        nearest = s.get("nearest")
        if nearest and nearest in evidence:
            lines.append(f"最接近的是「{catalog[nearest].title}」，{evidence[nearest]['verified_price']} 元。要不要放宽一下预算？")
    return "\n".join(lines)
