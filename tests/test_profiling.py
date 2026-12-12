"""Product Profiling（单位归一化、实时价）、Review Insight（评论方面统计）、Recommendation（排序依赖过滤和评价）。"""

from dataclasses import replace

from shopping_agent.catalog import load_catalog
from shopping_agent.config import load_settings
from shopping_agent.loop import build_agent
from shopping_agent.profiling import normalize_spec, pros_cons, review_aspects
from shopping_agent.store import KVStore
from shopping_agent.tools import ToolContext, call_tool

SETTINGS = replace(load_settings(), tool_backoff_ms=0)
CATALOG = load_catalog(SETTINGS.catalog_path)


def test_units_are_normalized_before_comparing():
    assert normalize_spec("0.23kg")["value"] == 230 and normalize_spec("230g")["unit"] == "g"
    assert normalize_spec("480分钟") == {"value": 8.0, "unit": "小时", "raw": "480分钟"}
    assert normalize_spec("355mm")["value"] == 35.5 and normalize_spec("35.5cm")["value"] == 35.5
    assert normalize_spec("8h")["value"] == 8 and normalize_spec("大约两斤")["value"] is None
    # 原始写法比字符串会出错，归一化后才可比
    assert normalize_spec("0.31kg")["value"] > normalize_spec("230g")["value"]


def test_review_aspects_are_scoped_by_category_and_counted_once_per_review():
    reviews = [{"id": "r1", "text": "有点吵，做工扎实，没有钢板音。"}, {"id": "r2", "text": "噪音大，晚上会吵到人，手感很好。"}]
    a = review_aspects(reviews, "机械键盘")
    assert a["噪音"]["negative"] == 2 and "降噪" not in a  # 键盘的“吵”是噪音，不是耳机的降噪
    assert a["做工"]["mentions"] == 1  # “做工扎实，没有钢板音”是同一条评论里的一次好评
    pros, cons = pros_cons(a)
    assert cons == ["噪音"] and a["噪音"]["quotes"][0][0] == "r1"


def test_price_conflict_and_pain_points_surface_in_tool_content():
    ctx = ToolContext(CATALOG, SETTINGS)
    p = call_tool("get_price", {"product_id": "E12"}, ctx)  # 列表价 489、实时价 529
    assert p["data"]["conflict"] and "不一致" in p["content"]
    r = call_tool("get_reviews", {"product_id": "E08"}, ctx)  # 模拟数据里 E08 的高频痛点是断连
    assert "连接" in r["data"]["cons"] and "高频痛点 连接" in r["content"]
    d = call_tool("get_product_detail", {"product_id": "S04"}, ctx)
    assert d["data"]["specs"]["重量"]["unit"] == "g" and "price" not in d["data"]  # 价格、库存走实时接口


def test_ranking_needs_filtering_and_uses_review_insight():
    a = build_agent(CATALOG, SETTINGS, KVStore(), None)
    out = a.invoke({"user_id": "u", "query": "想买个500以内的蓝牙耳机，不要小米"}, {"configurable": {"thread_id": "t"}})
    rank = next(e for e in out["trace"] if e["type"] == "tool" and e["tool"] == "rank_products")
    assert set(rank["args"]["product_ids"]) == set(out["shown"])  # 只排通过过滤的
    assert set(out["review_insight"]) == set(out["shown"])  # 只给通过过滤的拉了评论
    assert "理由：" in out["response"] and "评论常夸" in out["response"]
