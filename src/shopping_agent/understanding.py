"""需求理解：意图识别 + 约束抽取 + 跨轮约束合并。

两种解析器输出同一个 TurnParse：
- rule_parse：规则版，离线可跑、结果确定，用作基线和 LLM 失败时的兜底；
- llm.LLMParser：大模型版（见 llm.py），覆盖更多口语表达。
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel

Intent = Literal["search", "compare", "detail", "clarify"]

CATEGORIES: dict[str, tuple[str, ...]] = {
    "蓝牙耳机": ("耳机", "耳塞", "airpods"),
    "手机": ("手机", "iphone"),
    "跑鞋": ("跑鞋", "跑步鞋", "运动鞋"),
    "机械键盘": ("键盘",),
}

def normalize_category(text: str | None) -> str | None:
    """把品类说法规范成商品库里的标准品类：“耳机” -> “蓝牙耳机”。认不出来返回 None。

    规则解析器靠 CATEGORIES 的同义词自然得到标准品类；大模型驱动时模型可能直接写“耳机”，
    不规范的话检索永远为空（实际遇到过：模型反复检索 5 次后兜底说没有商品）。
    """
    if not text:
        return None
    low = text.strip().lower()
    if low in CATEGORIES:
        return low
    for cat, kws in CATEGORIES.items():
        if cat in low or any(k in low for k in kws):
            return cat
    return None


BRANDS: dict[str, tuple[str, ...]] = {
    "小米": ("小米", "红米", "redmi", "xiaomi"),
    "华为": ("华为", "huawei"),
    "苹果": ("苹果", "apple", "iphone", "airpods"),
    "索尼": ("索尼", "sony"),
    "漫步者": ("漫步者", "edifier"),
    "倍思": ("倍思", "baseus"),
    "OPPO": ("oppo",),
    "vivo": ("vivo", "iqoo"),
    "一加": ("一加", "oneplus"),
    "耐克": ("耐克", "nike"),
    "阿迪达斯": ("阿迪达斯", "阿迪", "adidas"),
    "李宁": ("李宁",),
    "安踏": ("安踏",),
    "罗技": ("罗技", "logitech"),
    "樱桃": ("樱桃", "cherry"),
    "达尔优": ("达尔优",),
    "阿米洛": ("阿米洛", "varmilo"),
}

FEATURES = ("降噪", "防水", "轻量", "缓震", "热插拔", "无线充电", "5G", "长续航")

CN_NUM = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5}

COMPARE_WORDS = ("对比", "比较", "哪个好", "哪个更", "区别", "差别", "vs", "pk")
CHEAPER_WORDS = ("更便宜", "便宜点", "便宜一些", "再便宜", "便宜一点")
EXCLUDE_RE = re.compile(r"(?:不要|别要|不考虑|除了|排除|不喜欢|不买)([^，,。！!？?；;]*)")
RANGE_RE = re.compile(r"(\d+)\s*(?:元|块)?\s*(?:到|至|-|~)\s*(\d+)")
MAX_RES = (
    re.compile(r"(\d+)\s*(?:元|块)?\s*(?:以内|以下|之内|内)"),
    re.compile(r"(?:不超过|不高于|低于|预算)\s*(\d+)"),
)
MIN_RE = re.compile(r"(\d+)\s*(?:元|块)?\s*以上")
REF_RE = re.compile(r"第\s*([一二两三四五1-5])\s*(?:个|款|台|双|把)?")

# 数值规格：“250克以内”“重量不超过 0.3kg”“续航30小时以上”“宽度不超过70厘米”
_SPEC_UNIT = r"(kg|千克|公斤|克|g|毫米|mm|厘米|cm|小时|h|分钟|min|mah|英寸)"
SPEC_RES = (
    (re.compile(r"(?:不超过|不大于|小于|低于|最多)\s*(\d+(?:\.\d+)?)\s*" + _SPEC_UNIT, re.I), "max"),
    (re.compile(r"(?:至少|不少于|不低于|大于|超过)\s*(\d+(?:\.\d+)?)\s*" + _SPEC_UNIT, re.I), "min"),
    (re.compile(r"(\d+(?:\.\d+)?)\s*" + _SPEC_UNIT + r"\s*(?:以内|以下|之内|内)", re.I), "max"),
    (re.compile(r"(\d+(?:\.\d+)?)\s*" + _SPEC_UNIT + r"\s*(?:以上)", re.I), "min"),
)
SPEC_NAMES = ("单耳重量", "重量", "续航", "电池", "屏幕", "长度", "宽度", "深度", "高度", "落差")
# 没说规格名时，按单位和品类推断是哪一项
SPEC_BY_UNIT = {("蓝牙耳机", "g"): "单耳重量", ("蓝牙耳机", "小时"): "续航", ("手机", "小时"): "续航", ("手机", "mAh"): "电池",
                ("手机", "英寸"): "屏幕", ("机械键盘", "cm"): "长度", ("跑鞋", "cm"): "落差"}
_DEFAULT_BY_UNIT = {"g": "重量"}


def parse_specs(text: str, category: str | None) -> tuple[dict[str, dict], str]:
    """返回 (规格约束, 去掉这些片段后的文本)。去掉是为了不让“250克以内”再被预算正则当成 250 元。"""
    from .profiling import normalize_spec

    out: dict[str, dict] = {}
    rest = text
    for rx, bound in SPEC_RES:
        for m in list(rx.finditer(rest)):
            n = normalize_spec(f"{m.group(1)}{m.group(2)}")
            if n["value"] is None:
                continue
            before = rest[max(0, m.start() - 8): m.start()]
            name = next((x for x in SPEC_NAMES if x in before), None) or SPEC_BY_UNIT.get((category, n["unit"])) \
                or _DEFAULT_BY_UNIT.get(n["unit"])
            if name == "重量" and category == "蓝牙耳机":
                name = "单耳重量"
            if name is None:
                continue
            out.setdefault(name, {"unit": n["unit"]})[bound] = n["value"]
            rest = rest.replace(m.group(0), " ", 1)
    return out, rest


class TurnParse(BaseModel):
    """单轮解析结果（只描述这一句话，跨轮合并在 merge_constraints 里做）。"""

    intent: Intent = "search"
    category: str | None = None
    budget_min: int | None = None
    budget_max: int | None = None
    brands_include: list[str] = []
    brands_exclude: list[str] = []
    features: list[str] = []
    refs: list[int] = []  # 1-based，指向上一次展示的商品
    cheaper: bool = False
    specs: dict[str, dict] = {}  # 数值规格硬约束：{"重量": {"max": 250.0, "unit": "g"}}，单位已归一化


def _find_brands(text: str) -> list[str]:
    low = text.lower()
    return [b for b, aliases in BRANDS.items() if any(a in low for a in aliases)]


def rule_parse(text: str) -> TurnParse:
    low = text.lower()
    p = TurnParse()

    for cat, kws in CATEGORIES.items():
        if any(k in low for k in kws):
            p.category = cat
            break

    p.specs, text = parse_specs(text, p.category)  # 先抽规格，剩下的文本再抽预算

    if m := RANGE_RE.search(text):
        p.budget_min, p.budget_max = sorted((int(m.group(1)), int(m.group(2))))
    else:
        for r in MAX_RES:
            if m := r.search(text):
                p.budget_max = int(m.group(1))
                break
        if m := MIN_RE.search(text):
            p.budget_min = int(m.group(1))

    excluded: list[str] = []
    for m in EXCLUDE_RE.finditer(text):
        span = re.split(r"要|想|只", m.group(1), maxsplit=1)[0]
        excluded += _find_brands(span)
    p.brands_exclude = sorted(set(excluded))
    p.brands_include = [b for b in _find_brands(text) if b not in p.brands_exclude]
    p.features = [f for f in FEATURES if f.lower() in low]

    for m in REF_RE.finditer(text):
        tok = m.group(1)
        p.refs.append(CN_NUM.get(tok) or int(tok))
    if not p.refs and any(w in text for w in ("这两个", "这俩", "前两个")):
        p.refs = [1, 2]

    p.cheaper = any(w in text for w in CHEAPER_WORDS)

    if any(w in low for w in COMPARE_WORDS):
        p.intent = "compare"
    elif len(p.refs) == 1 and not p.cheaper:
        p.intent = "detail"
    else:
        p.intent = "search"
    return p


SPLIT_RE = re.compile(r"[，,；;。]|和|还有|以及|另外|再来|再要|顺便")


def split_subrequests(text: str) -> list[TurnParse]:
    """一句话里要了多个品类（“500 以内的降噪耳机，再来一把 300 以内的机械键盘”）时，拆成每个品类一个子需求。

    先按连接词切成片段，每段单独解析；没提品类的片段并到前一个品类上。只有一个品类时返回 [整句的解析结果]。
    “各 500 以内”这种写在最后、对所有品类生效的预算，补给没有自己预算的子需求。
    """
    whole = rule_parse(text)
    parts: list[TurnParse] = []
    for seg in (x for x in SPLIT_RE.split(text) if x and x.strip()):
        p = rule_parse(seg)
        if p.category and all(q.category != p.category for q in parts):
            parts.append(p)
        elif parts:  # 没提品类：属于前一个品类（比如“要降噪的”）
            prev = parts[-1]
            prev.budget_max = prev.budget_max if prev.budget_max is not None else p.budget_max
            prev.budget_min = prev.budget_min if prev.budget_min is not None else p.budget_min
            prev.features = sorted(set(prev.features) | set(p.features))
            prev.brands_exclude = sorted(set(prev.brands_exclude) | set(p.brands_exclude))
            prev.brands_include = list(dict.fromkeys(prev.brands_include + p.brands_include))
    if len(parts) < 2:
        return [whole]
    if "各" in text and whole.budget_max is not None:
        for p in parts:
            if p.budget_max is None:
                p.budget_max = whole.budget_max
    return parts


def merge_constraints(prev: dict[str, Any], p: TurnParse) -> dict[str, Any]:
    """把本轮解析结果合并进跨轮约束。规则见 state_delta.py（delta_from_parse + apply_delta）。"""
    from .state_delta import apply_delta, delta_from_parse

    return apply_delta(prev, delta_from_parse(prev, p)).constraints


def diff_constraints(prev: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    """本轮约束变化：新增 / 修改 / 删除。

    每轮只记录 diff，而不是让模型每轮重新抽一遍全部约束：
    - 便于 trace 里看清“有没有更便宜的”到底改了什么；
    - 长期记忆只从 diff 里抽事实，同一个约束被沿用不算用户“又说了一遍”。
    """

    def empty(v: Any) -> bool:
        return v is None or v == [] or v == ""

    added, changed, removed = {}, {}, []
    for k in sorted(set(prev) | set(new)):
        a, b = prev.get(k), new.get(k)
        if empty(a) and not empty(b):
            added[k] = b
        elif not empty(a) and empty(b):
            removed.append(k)
        elif not empty(a) and a != b:
            changed[k] = {"from": a, "to": b}
    return {"added": added, "changed": changed, "removed": removed}
