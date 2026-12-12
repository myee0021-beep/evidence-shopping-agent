"""个人助理：把多个领域 Agent（购物、截止日期提醒）挂在同一个 harness 上，由一个入口分流。

    from personal_agent import build_personal_agent
    pa = build_personal_agent()
    pa.chat("u1", "t1", "500以内的蓝牙耳机")      # -> 购物
    pa.chat("u1", "t1", "第二个怎么样")            # -> 还在购物（粘性）
    pa.chat("u1", "t1", "ICLR 投稿 2027-01-30 截止")  # -> 截止日期
    pa.proactive("u1")                              # 主动提醒
"""

from __future__ import annotations

from datetime import date
from typing import Any, Callable

from agent_harness.router import PersonalAgent, Route, Router
from agent_harness.store import KVStore
from deadline_agent import DeadlineAgent
from shopping_agent.catalog import load_catalog
from shopping_agent.config import load_settings
from shopping_agent.loop import build_agent
from shopping_agent.understanding import BRANDS, CATEGORIES

SHOPPING_WORDS = ("买", "推荐", "便宜", "预算", "对比", "价格", "多少钱", "元", "款")
DEADLINE_WORDS = ("截止", "deadline", "ddl", "投稿", "提醒", "到期", "报名")


def build_personal_agent(store: KVStore | None = None, today: Callable[[], date] = date.today,
                         shopping_model: Any = None, settings: Any = None) -> PersonalAgent:
    settings = settings or load_settings()
    store = store if store is not None else KVStore()  # 两个领域共用一个长期存储（不同命名空间）
    shopping = build_agent(load_catalog(settings.catalog_path), settings, store, model=shopping_model)
    deadline = DeadlineAgent(store=store, today=today)
    shop_kw = SHOPPING_WORDS + tuple(CATEGORIES) + tuple(k for ks in CATEGORIES.values() for k in ks) \
        + tuple(a for aliases in BRANDS.values() for a in aliases)
    return PersonalAgent(Router([
        Route("shopping", shopping, shop_kw, "挑选、比较商品"),
        Route("deadline", deadline, DEADLINE_WORDS, "记录和提醒截止日期"),
    ]))
