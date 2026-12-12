"""商品信息聚合（Product Profiling）和评价分析（Review Insight）用到的确定性处理。

- normalize_spec：规格单位归一化。重量统一成 g，长度统一成 cm，时长统一成小时；
  对比、排序、展示都只用归一化后的值，避免“0.23kg 比 230g 轻”这种比较错误；
- review_aspects：从评论里按“方面”抽取好评 / 差评，给出提及次数、好评率和原文出处（评论 ID）。
  用词表 + 否定词判断，确定、可测；大模型驱动时模型还能看到原文自己总结，这里的统计是它的证据底座。
"""

from __future__ import annotations

import re
from typing import Any

_NUM = r"(\d+(?:\.\d+)?)"
UNITS = {  # 单位 -> (标准单位, 换算系数)
    "kg": ("g", 1000.0), "g": ("g", 1.0), "千克": ("g", 1000.0), "公斤": ("g", 1000.0), "克": ("g", 1.0),
    "mm": ("cm", 0.1), "cm": ("cm", 1.0), "毫米": ("cm", 0.1), "厘米": ("cm", 1.0),
    "分钟": ("小时", 1 / 60), "min": ("小时", 1 / 60), "小时": ("小时", 1.0), "h": ("小时", 1.0),
    "英寸": ("英寸", 1.0), "mAh": ("mAh", 1.0), "键": ("键", 1.0),
}
_SPEC_RE = re.compile(_NUM + r"\s*(" + "|".join(sorted(map(re.escape, UNITS), key=len, reverse=True)) + r")$", re.I)


def normalize_spec(raw: str) -> dict[str, Any]:
    """'0.23kg' -> {'value': 230.0, 'unit': 'g', 'raw': '0.23kg'}；认不出来的单位原样返回（value=None）。"""
    m = _SPEC_RE.match(raw.strip())
    if not m:
        return {"value": None, "unit": None, "raw": raw}
    unit_key = next(k for k in UNITS if k.lower() == m.group(2).lower())
    unit, factor = UNITS[unit_key]
    return {"value": round(float(m.group(1)) * factor, 2), "unit": unit, "raw": raw}


def spec_violations(specs: dict[str, str], limits: dict[str, dict[str, Any]]) -> list[str]:
    """数值规格硬约束（尺寸、重量、续航……）：按归一化后的值比较。

    limits = {"重量": {"max": 250, "unit": "g"}}。商品没有这项规格、或单位对不上，记 spec_unknown（无法确认，不能推荐，
    但要告诉用户“这款缺少重量数据”）；超出范围记 spec_out_of_range。
    """
    out = []
    norm = normalize_specs(specs)
    for name, lim in limits.items():
        n = norm.get(name)
        if n is None or n["value"] is None or (lim.get("unit") and n["unit"] != lim["unit"]):
            out.append(f"spec_unknown:{name}")
            continue
        if (lim.get("max") is not None and n["value"] > lim["max"]) or (lim.get("min") is not None and n["value"] < lim["min"]):
            out.append(f"spec_out_of_range:{name}")
    return out


def normalize_specs(specs: dict[str, str]) -> dict[str, dict[str, Any]]:
    return {k: normalize_spec(v) for k, v in specs.items()}


def spec_text(n: dict[str, Any]) -> str:
    if n["value"] is None:
        return n["raw"]
    v = int(n["value"]) if float(n["value"]).is_integer() else n["value"]
    return f"{v}{n['unit']}"


# ---------- 评价分析 ----------

ASPECT_WORDS = {
    "降噪": ("降噪", "吵", "安静"), "续航": ("续航", "充一次", "要充", "没电", "掉电"), "音质": ("音质", "低音", "高音"),
    "佩戴": ("佩戴", "戴着", "戴久", "耳朵疼", "不掉"), "连接": ("连接", "断连", "开盖就连", "掉线", "接收器", "蓝牙", "延迟"),
    "拍照": ("拍照", "夜景", "暗光"), "发热": ("发热", "热", "温控"), "流畅": ("流畅", "卡顿", "卡", "顺"),
    "手感": ("手感", "拿着", "单手", "打字", "按键", "段落"), "缓震": ("缓震", "脚感", "膝盖"), "轻量": ("轻", "重量", "重"),
    "耐磨": ("耐磨", "磨"), "尺码": ("尺码", "鞋楦", "大半码"), "噪音": ("噪音", "声音", "吵", "安静"),
    "做工": ("做工", "钢板音", "毛刺"),
}
# 每个品类关心的方面（同一个词在不同品类里意思不同：耳机的“吵”是降噪，键盘的“吵”是噪音）
CATEGORY_ASPECTS = {
    "蓝牙耳机": ("降噪", "续航", "音质", "佩戴", "连接"),
    "手机": ("续航", "拍照", "发热", "流畅", "手感"),
    "跑鞋": ("缓震", "轻量", "耐磨", "尺码"),
    "机械键盘": ("噪音", "手感", "做工", "连接"),
}
NEG = ("一般", "不太", "不行", "差", "吵", "疼", "断连", "掉线", "延迟", "短", "没电", "掉电快", "快", "糊", "偏色", "发热", "卡",
       "偏重", "有点重", "偏硬", "不舒服", "磨得快", "偏小", "偏窄", "涩", "晃", "毛刺", "刺", "闷", "不稳", "噪音大", "累")
POS = ("很好", "不错", "很强", "挺强", "舒服", "很稳", "稳定", "很长", "很顶", "清楚", "流畅", "很顺", "很轻", "耐磨", "标准", "正好",
       "扎实", "安静", "不大", "不怎么热", "不掉", "满意", "足")


def _polarity(clause: str) -> int | None:
    # 先看正面说法里的“不 X”类（“不怎么热”“声音不大”是好评），再看负面词
    if any(w in clause for w in ("不怎么热", "声音不大", "不掉", "没有钢板音", "不累")):
        return 1
    if any(w in clause for w in NEG):
        return -1
    if any(w in clause for w in POS):
        return 1
    return None


def review_aspects(reviews: list[dict[str, Any]], category: str | None = None) -> dict[str, dict[str, Any]]:
    """{方面: {mentions, positive, negative, positive_rate, quotes: [(评论ID, 原文片段)]}}，按提及次数排序。"""
    stats: dict[str, dict[str, Any]] = {}
    for r in reviews:
        seen: set[str] = set()  # 一条评论里同一个方面只算一次（“做工扎实，没有钢板音”是一次好评）
        for clause in re.split(r"[，,。；;！!]", r["text"]):
            clause = clause.strip()
            if not clause:
                continue
            names = CATEGORY_ASPECTS.get(category or "", tuple(ASPECT_WORDS))
            aspect = next((a for a in names if any(w in clause for w in ASPECT_WORDS[a])), None)
            pol = _polarity(clause) if aspect else None
            if aspect is None or pol is None or aspect in seen:
                continue
            seen.add(aspect)
            st = stats.setdefault(aspect, {"mentions": 0, "positive": 0, "negative": 0, "quotes": []})
            st["mentions"] += 1
            st["positive" if pol > 0 else "negative"] += 1
            if len(st["quotes"]) < 2:
                st["quotes"].append([r["id"], clause])
    for st in stats.values():
        st["positive_rate"] = round(st["positive"] / st["mentions"], 2)
    return dict(sorted(stats.items(), key=lambda kv: -kv[1]["mentions"]))


def pros_cons(aspects: dict[str, dict[str, Any]], min_mentions: int = 2) -> tuple[list[str], list[str]]:
    """优点：提及 ≥ 2 次且好评率 ≥ 0.7；高频痛点：提及 ≥ 2 次且好评率 ≤ 0.4。"""
    pros = [a for a, st in aspects.items() if st["mentions"] >= min_mentions and st["positive_rate"] >= 0.7]
    cons = [a for a, st in aspects.items() if st["mentions"] >= min_mentions and st["positive_rate"] <= 0.4]
    return pros, cons
