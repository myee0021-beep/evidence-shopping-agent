"""bad case 回流：把评测（或线上日志）里失败的轮次整理成“候选用例”，人工看过再并入评测集。

    python eval/harvest_badcases.py eval/results/cases/failed_traces.jsonl         # 生成候选
    python eval/harvest_badcases.py --accept eval/badcase_candidates.jsonl          # 把人工标过的并入用例集

流程：
1. 读失败轨迹，按（归因, 失败项去掉商品 ID 后的形状）去重——同一个问题只留一条代表，计数记下来；
2. 每条写成候选：用户原话、Agent 实际回复 / 路由 / 技能、失败项、归因，加一个空的 expect 和 review 字段；
3. 人看：期望是不是写错了（评测集的 bug）、Agent 是不是真错了（Agent 的 bug）、要不要收进评测集。
   review 填 "accept" 并补全 expect 的，--accept 才会并入 eval/cases_harvested.jsonl；
4. 修完 Agent / skill 再跑评测，这条用例从此守住这个问题，不会再退回去。

不自动生成 expect：自动写的期望就是“Agent 现在的输出”，等于让考生自己出题。
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ID_RE = re.compile(r"\b[A-Z]\d{2,}\b")


def signature(rec: dict) -> tuple[str, str]:
    shape = "；".join(sorted(ID_RE.sub("<id>", f) for f in rec["failures"]))
    return rec["attribution"], shape


def harvest(paths: list[Path]) -> list[dict]:
    recs = [json.loads(line) for p in paths for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    counts = Counter(signature(r) for r in recs)
    seen, out = set(), []
    for r in recs:
        sig = signature(r)
        if sig in seen:
            continue
        seen.add(sig)
        out.append({
            "id": f"harvested_{r['case_id']}_t{r['turn']}",
            "source": r["case_id"],
            "tags": r.get("tags", []) + ["回流"],
            "attribution": r["attribution"],
            "same_problem_count": counts[sig],
            "turns": [{"user": r["user"], "expect": {}}],
            "observed": {"route": r.get("route"), "skill": r.get("skill"), "response": r.get("response", "")[:300]},
            "failures": r["failures"],
            "review": "",  # 人工填：accept / eval_bug / ignore
        })
    out.sort(key=lambda c: -c["same_problem_count"])
    return out


def accept(path: Path, dest: Path) -> int:
    n = 0
    with open(dest, "a", encoding="utf-8") as f:
        for line in path.read_text(encoding="utf-8").splitlines():
            c = json.loads(line)
            if c.get("review") != "accept":
                continue
            if not all(t.get("expect") for t in c["turns"]):
                raise SystemExit(f"{c['id']} 标了 accept 但 expect 是空的：先写清楚期望")
            f.write(json.dumps({"id": c["id"], "tags": c["tags"], "turns": c["turns"]}, ensure_ascii=False) + "\n")
            n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="*", type=Path, help="failed_traces.jsonl（可以多个）")
    ap.add_argument("--out", type=Path, default=ROOT / "badcase_candidates.jsonl")
    ap.add_argument("--accept", type=Path, help="把人工标为 accept 的候选并入 --dest")
    ap.add_argument("--dest", type=Path, default=ROOT / "cases_harvested.jsonl")
    args = ap.parse_args()
    if args.accept:
        print(f"并入 {accept(args.accept, args.dest)} 条到 {args.dest}")
        return
    cands = harvest(args.traces)
    args.out.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cands), encoding="utf-8")
    print(f"{sum(c['same_problem_count'] for c in cands)} 条失败 -> {len(cands)} 个不同问题，写到 {args.out}")
    for c in cands[:10]:
        print(f"  x{c['same_problem_count']:<3} {c['attribution']:<32} {c['turns'][0]['user'][:24]}  {c['failures'][0][:50]}")


if __name__ == "__main__":
    main()
