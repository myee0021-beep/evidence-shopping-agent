"""个人助理入口：网页端一个对话框，按消息分流到对应的场景 Agent。

现在仓库里只有购物这一个场景；其他场景（邮件、日程……）不在这个仓库里，没命中购物的消息给一句通用回复。
新场景接进来 = 在 Router 里加一条 Route，场景 Agent 都建在同一个 agent_harness 上。

    from personal_agent import build_personal_agent
    pa = build_personal_agent()
    pa.chat("u1", "t1", "500以内的蓝牙耳机")   # -> 购物（关键词）
    pa.chat("u1", "t1", "第二个怎么样")         # -> 还在购物（会话粘性）
    pa.chat("u1", "t2", "你好")                 # -> 通用回复
"""

from __future__ import annotations

from typing import Any

from agent_harness.router import PersonalAgent, Route, Router
from agent_harness.store import KVStore
from shopping_agent.catalog import load_catalog
from shopping_agent.config import load_settings
from shopping_agent.loop import build_agent
from shopping_agent.understanding import BRANDS, CATEGORIES

SHOPPING_WORDS = ("买", "推荐", "便宜", "预算", "对比", "价格", "多少钱", "元", "款")


def build_personal_agent(store: KVStore | None = None, shopping_model: Any = None, settings: Any = None) -> PersonalAgent:
    settings = settings or load_settings()
    store = store if store is not None else KVStore()
    shopping = build_agent(load_catalog(settings.catalog_path), settings, store, model=shopping_model)
    shop_kw = SHOPPING_WORDS + tuple(CATEGORIES) + tuple(k for ks in CATEGORIES.values() for k in ks) \
        + tuple(a for aliases in BRANDS.values() for a in aliases)
    return PersonalAgent(Router([Route("shopping", shopping, shop_kw, "挑选、比较商品")]))
