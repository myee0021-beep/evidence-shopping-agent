"""skill 迭代：几版 skill（加上“裸工具”）在同一套用例上跑，对比指标，并抽样失败轮次给人看。

    python eval/skill_iterate.py                                          # 当前版 vs 裸工具
    python eval/skill_iterate.py --versions eval/skill_versions/v0_no_verify src/shopping_agent/skill_library
    python eval/skill_iterate.py --model llm --k 3                        # 用大模型驱动（skill 正文才真正起作用）

这是“不改参数的训练”：
    跑指标 -> 抽样看失败（sample_failures.md）-> 改 SKILL.md（步骤、条件、allowed-tools、描述）
    -> 再跑 -> 指标不降才换上新版；bad case 用 harvest_badcases.py 回流进评测集。

注意：默认的规则策略不读 SKILL.md 正文，只受 allowed-tools 白名单（代码强制）影响；
要看正文写法的影响（描述写得好不好、步骤写没写清），必须 --model llm。
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "src"))

from run_eval import run  # noqa: E402

COLS = (
    ("工具调用", "工具调用正确率 tool_call_accuracy"),
    ("硬约束满足", "硬约束满足率 hard_constraint_satisfaction"),
    ("路由准确", "路由准确率 route_accuracy"),
    ("单轮成功", "单轮成功率 turn_success"),
    ("pass@1", "端到端任务成功率 pass@1"),
)


def fmt(v) -> str:
    return "—" if v is None else f"{v:.0%}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--versions", nargs="*", default=[], help="skill 目录，按新旧顺序；默认只比当前版")
    ap.add_argument("--cases", nargs="*", default=["cases.jsonl", "cases_hard.jsonl"])
    ap.add_argument("--model", default="rules", choices=["rules", "llm"])
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--sample", type=int, default=3, help="每个版本抽几条失败给人看")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "skill_iterate.md")
    args = ap.parse_args()

    variants = [("裸工具（不用 skill）", None, "skills")] + [(f"skill: {Path(v).name}", v, "") for v in args.versions]
    if not args.versions:
        variants.append(("skill: 当前版", None, ""))
    rng = random.Random(0)
    table, samples = [], []
    for cases in args.cases:
        table += [f"\n### {cases}（{args.model}，k={args.k}）\n",
                  "| 版本 | " + " | ".join(c for c, _ in COLS) + " | 主要失败归因 |", "|" + " --- |" * (len(COLS) + 2)]
        for label, lib, ab in variants:
            ns = SimpleNamespace(cases=cases, k=args.k, llm=False, hybrid=False, ablate=ab, model=args.model,
                                 skill_library=lib, out_suffix="")
            s = run(ns)
            top = sorted(s["failures_by_stage"].items(), key=lambda kv: -kv[1])[:2]
            table.append(f"| {label} | " + " | ".join(fmt(s["metrics"][k]) for _, k in COLS)
                         + f" | {'、'.join(f'{k}×{v}' for k, v in top) or '—'} |")
            stem = Path(cases).stem + ("__no_skills" if ab else "") + (f"__skills_{Path(lib).name}" if lib else "")
            failed = [json.loads(x) for x in (ROOT / "results" / stem / "failed_traces.jsonl").read_text(encoding="utf-8").splitlines() if x]
            for r in rng.sample(failed, min(args.sample, len(failed))):
                samples.append(f"- **{label} / {cases} / {r['case_id']} 第 {r['turn']} 轮** 「{r['user']}」\n"
                               f"  - 归因：`{r['attribution']}`；失败项：{'；'.join(r['failures'])[:200]}\n"
                               f"  - 回复：{r.get('response', '')[:120]!r}\n  - 人工结论：")
    text = "\n".join(["# skill 迭代对比", *table, "\n## 抽样失败（人工看，填结论后再改 SKILL.md）\n", *samples]) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
