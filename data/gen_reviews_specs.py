"""给模拟商品库生成评论和规格（一次性脚本，结果已写进 products.json，改了规则再跑一遍）。

    python data/gen_reviews_specs.py

- 规格故意用混合单位（g / kg、mm / cm、小时 / 分钟 / h），给 Product Profiling 的单位归一化用；
- 评论是模板拼出来的模拟文本，好评率跟着评分走；有属性（如“降噪”）的商品，对应方面多是好评；
  少数商品故意加一个高频痛点（断连、发热、偏重、噪音），给 Review Insight 提取“高频痛点”用；
- 用商品 ID 做随机种子，结果可复现。数据是编的，不代表任何真实商品的口碑。
"""

from __future__ import annotations

import json
import random
from datetime import date, timedelta
from pathlib import Path

PATH = Path(__file__).resolve().parent / "products.json"

# 方面 -> (好评说法, 差评说法)；和属性的对应关系
ASPECTS = {
    "蓝牙耳机": {
        "降噪": (["降噪效果很好，地铁里基本听不到", "降噪挺强的"], ["降噪一般，地铁里还是吵", "降噪不太行"]),
        "续航": (["续航很长，一周充一次", "续航不错"], ["续航一般，半天就要充", "续航有点短"]),
        "音质": (["音质清楚，低音也足", "音质不错"], ["音质一般，有点闷", "高音有点刺"]),
        "佩戴": (["戴着很舒服，跑步也不掉", "佩戴舒服"], ["戴久了耳朵疼", "佩戴不太稳"]),
        "连接": (["连接很稳，开盖就连", "连接稳定"], ["经常断连，很烦", "偶尔断连"]),
    },
    "手机": {
        "续航": (["续航很顶，重度用一天没问题", "续航不错"], ["续航一般，下午就没电", "掉电有点快"]),
        "拍照": (["拍照清楚，夜景也好", "拍照不错"], ["拍照一般，暗光糊", "拍照偏色"]),
        "发热": (["打游戏也不怎么热", "温控不错"], ["玩一会儿就发热", "发热明显"]),
        "流畅": (["系统很流畅", "用着很顺"], ["偶尔卡顿", "动画有点卡"]),
        "手感": (["手感很好，不重", "拿着舒服"], ["偏重，单手拿久了累", "手感一般"]),
    },
    "跑鞋": {
        "缓震": (["缓震很好，长距离脚不累", "脚感软，缓震不错"], ["缓震偏硬，跑久了膝盖不舒服", "缓震一般"]),
        "轻量": (["很轻，跑起来没负担", "重量很轻"], ["有点重", "偏重，不适合比赛"]),
        "耐磨": (["大底耐磨，跑了三百公里还好", "挺耐磨"], ["大底磨得快", "不太耐磨"]),
        "尺码": (["尺码标准", "尺码正好"], ["尺码偏小，建议大半码", "鞋楦偏窄"]),
    },
    "机械键盘": {
        "手感": (["手感很好，段落清楚", "打字手感不错"], ["手感一般，有点涩", "按键有点晃"]),
        "噪音": (["声音不大，办公室能用", "很安静"], ["噪音大，晚上会吵到人", "有点吵"]),
        "做工": (["做工扎实，没有钢板音", "做工不错"], ["做工一般，有钢板音", "边缘有毛刺"]),
        "连接": (["连接稳定，不掉线", "接收器很稳"], ["无线偶尔掉线", "蓝牙有延迟"]),
    },
}
FEATURE_ASPECT = {"降噪": "降噪", "长续航": "续航", "轻量": "轻量", "缓震": "缓震", "热插拔": "手感"}
MISSING_SPEC = {"S08": "重量", "E14": "续航"}  # 详情页缺这项数据
PAIN = {"E08": "连接", "E14": "音质", "P01": "发热", "P10": "拍照", "S04": "轻量", "S07": "尺码", "K02": "噪音", "K06": "做工"}
OPENERS = ["", "用了两周，", "买来送人的，", "第二次买了，", "对比了好几款，"]


def specs(p: dict, rng: random.Random) -> dict[str, str]:
    c, light = p["category"], "轻量" in p["features"]
    if c == "蓝牙耳机":
        w = round(rng.uniform(3.8, 4.6) if light else rng.uniform(4.6, 6.5), 1)
        h = rng.choice([24, 28, 30, 36, 40]) if "长续航" in p["features"] else rng.choice([6, 7, 8])
        battery = rng.choice([f"{h}小时", f"{h}h", f"{h * 60}分钟"])
        return {"单耳重量": f"{w}g", "续航": battery}
    if c == "手机":
        w = rng.randint(175, 230)
        return {"重量": rng.choice([f"{w}g", f"{w / 1000:.3f}kg"]), "屏幕": f"{rng.choice([6.1, 6.3, 6.6, 6.7, 6.8])}英寸",
                "电池": f"{rng.choice([4000, 4500, 5000, 5500, 6000, 6500]) if '长续航' not in p['features'] else rng.choice([6000, 6500, 7000])}mAh"}
    if c == "跑鞋":
        w = rng.randint(180, 230) if light else rng.randint(240, 320)
        drop = rng.choice([6, 8, 10])
        return {"重量": rng.choice([f"{w}g", f"{w / 1000:.2f}kg"]), "落差": rng.choice([f"{drop}mm", f"{drop / 10}cm"])}
    w = rng.randint(650, 900) if light else rng.randint(900, 1300)
    length = rng.choice([355, 360, 440])
    return {"重量": rng.choice([f"{w}g", f"{w / 1000:.2f}kg"]), "长度": rng.choice([f"{length}mm", f"{length / 10}cm"]),
            "键数": f"{87 if length < 400 else 104}键"}


def reviews(p: dict, rng: random.Random) -> list[dict]:
    aspects = ASPECTS[p["category"]]
    p_good = min(0.95, max(0.35, (p["rating"] - 3.9) / 1.0 + 0.3))
    feature_aspects = {FEATURE_ASPECT[f] for f in p["features"] if FEATURE_ASPECT.get(f) in aspects}
    pain = PAIN.get(p["id"])
    out = []
    updated = date.fromisoformat(p["updated_at"])
    # 没有降噪功能的耳机，评论不会去夸降噪：只从它“有”的方面里挑
    names = sorted(a for a in aspects if not (a == "降噪" and "降噪" not in p["features"]))
    for i in range(8):
        picked = rng.sample(names, 2)
        if pain and i % 2 == 0 and pain not in picked:
            picked[0] = pain
        clauses, stars = [], []
        for a in picked:
            good = rng.random() < (0.9 if a in feature_aspects else p_good)
            if a == pain:
                good = rng.random() < 0.15
            clauses.append(rng.choice(aspects[a][0 if good else 1]))
            stars.append(5 if good else 2)
        out.append({
            "id": f"{p['id']}-r{i + 1}",
            "rating": round(sum(stars) / len(stars)),
            "text": rng.choice(OPENERS) + "，".join(clauses) + "。",
            "date": (updated - timedelta(days=rng.randint(1, 90))).isoformat(),
        })
    return out


def main() -> None:
    items = json.loads(PATH.read_text(encoding="utf-8"))
    for p in items:
        rng = random.Random(p["id"])
        p["specs"] = specs(p, rng)
        p["specs"].pop(MISSING_SPEC.get(p["id"], ""), None)
        p["reviews"] = reviews(p, rng)
    PATH.write_text(json.dumps(items, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"写入 {len(items)} 个商品的规格和评论")


if __name__ == "__main__":
    main()
