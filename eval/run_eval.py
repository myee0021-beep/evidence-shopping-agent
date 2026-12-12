"""分层评测：检索 -> 硬约束 -> 工具调用 -> 记忆 -> 路由 -> 端到端，外加分阶段时延。

    python eval/run_eval.py                              # 基础用例，规则解析器
    python eval/run_eval.py --cases cases_hard.jsonl     # 口语化难例
    python eval/run_eval.py --k 3 --llm                  # LLM 解析器，每个用例跑 3 次，算 pass^3
    python eval/run_eval.py --hybrid                     # 规则优先、搞不定才调 LLM
    python eval/run_eval.py --ablate evidence,replan     # 消融：关掉指定模块
    python eval/run_eval.py --skill-library DIR          # 换一版 skill（SKILL.md 目录）跑，对比 skill 迭代

产出（按用例文件分目录）：
    eval/results/<用例文件名>/summary.json        各项指标
    eval/results/<用例文件名>/failed_traces.jsonl 失败轮次的完整轨迹 + 错误归因
                                                 （用 python -m shopping_agent.trace 回放）
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shopping_agent.store import KVStore  # noqa: E402

from shopping_agent.catalog import load_catalog  # noqa: E402
from shopping_agent.cli import make_parser  # noqa: E402
from shopping_agent.config import load_settings  # noqa: E402
from shopping_agent.context import count_tokens  # noqa: E402
from shopping_agent.loop import build_agent, pinned_state  # noqa: E402
from shopping_agent.profiling import spec_violations  # noqa: E402
from shopping_agent.trace import attribute, turn_events  # noqa: E402


def p95(xs: list[float]) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(0.95 * (len(xs) - 1))))] if xs else 0.0


def rate(xs: list[bool]) -> float | None:
    return round(sum(xs) / len(xs), 4) if xs else None


def same(actual, expected) -> bool:
    if isinstance(expected, list):
        return sorted(actual or []) == sorted(expected)
    return actual == expected


def true_price(p) -> int:
    return p.detail_price if p.detail_price is not None else p.price


def hard_ok(pid: str, out: dict, catalog) -> bool:
    """展示出来的商品是否满足硬约束。

    按商品库里的真实值判（详情页价格、真实库存），不用 Agent 自己的证据记录：
    否则关掉证据层后，Agent 相信列表价，评测也跟着相信列表价，等于让考生自己改卷。
    """
    p = catalog[pid]
    plan = out.get("plan_constraints") or {}
    if p.category in plan:  # 计划模式：每个品类按它自己的约束判
        c = plan[p.category]
    else:
        c = {k: v for k, v in out["constraints"].items() if k not in out.get("relaxed", [])}
    price = true_price(p)
    return (
        p.category == c.get("category")
        and (c.get("budget_max") is None or price <= c["budget_max"])
        and (c.get("budget_min") is None or price >= c["budget_min"])
        and p.brand not in c.get("brands_exclude", [])
        and (not c.get("brands_include") or p.brand in c["brands_include"])
        and p.stock > 0
        and not spec_violations(p.specs, c.get("specs") or {})
    )


def run(args) -> dict:
    settings = load_settings()
    catalog = load_catalog(settings.catalog_path)
    parser = getattr(args, "parser_obj", None)
    if parser is None and (args.llm or getattr(args, "hybrid", False)):
        parser = make_parser(settings)
        if getattr(args, "hybrid", False):
            from shopping_agent.llm import HybridParser

            parser = HybridParser(parser)
    ablate = frozenset(x for x in (getattr(args, "ablate", "") or "").split(",") if x)
    # 驱动主循环的模型：默认规则策略；--model llm 用大模型（需要 LLM_API_KEY）
    model = None
    if getattr(args, "model", "rules") == "llm":
        from shopping_agent.cli import make_model

        model = make_model(replace(settings, agent_model="llm"))
        if model is None:
            raise SystemExit("--model llm 需要设置 LLM_API_KEY")
    lines = (ROOT / "eval" / args.cases).read_text(encoding="utf-8").splitlines()
    cases = [json.loads(line) for line in lines if line.strip()]

    m = defaultdict(list)  # 指标名 -> list[bool | float]
    node_lat = defaultdict(list)
    e2e_lat: list[float] = []
    window_tokens: list[int] = []
    compactions = 0
    case_runs: dict[str, list[bool]] = defaultdict(list)
    by_tag: dict[str, list[bool]] = defaultdict(list)  # 维度拆分：能力标签（约束抽取、指代消解……）
    by_cat: dict[str, list[bool]] = defaultdict(list)  # 维度拆分：商品品类
    failed = []

    for run_idx in range(args.k):
        for case in cases:
            agent = build_agent(catalog, settings, KVStore(), None, parser, ablate=ablate, model=model,
                                skill_dir=getattr(args, "skill_library", None))
            user = case.get("user_id", "eval_user")
            prev_top_price = None
            case_ok = True
            for t_idx, turn in enumerate(case["turns"], 1):
                thread = f"{case['id']}-{run_idx}-{turn.get('thread', 'main')}"
                start = time.perf_counter()
                out = agent.invoke({"user_id": user, "query": turn["user"]}, {"configurable": {"thread_id": thread}})
                e2e_lat.append((time.perf_counter() - start) * 1000)
                # 下一轮发给模型的窗口：固定注入的状态 + （可能已压缩的）对话历史
                window_tokens.append(count_tokens(pinned_state(out) + out["messages"]))
                compactions += out.get("context", {}).get("status") in ("compacted", "summary_failed")
                exp = turn.get("expect", {})
                events = turn_events(out["trace"], out["turn"])
                for e in events:
                    if e["type"] == "step":
                        node_lat["model_step"].append(e["latency_ms"])
                    elif e["type"] == "tool":
                        node_lat[f"tool:{e['tool']}"].append(e["latency_ms"])
                fails = []

                if "route" in exp:  # 列表：几种都算对（只用于确实有歧义的说法，比如展示了 3 个时说“这两个”）
                    ok = out["route"] in exp["route"] if isinstance(exp["route"], list) else out["route"] == exp["route"]
                    m["route_accuracy"].append(ok)
                    ok or fails.append(f"route={out['route']} 期望 {exp['route']}")

                for key, val in exp.get("constraints", {}).items():
                    ok = same(out["constraints"].get(key), val)
                    m["constraint_extraction"].append(ok)
                    ok or fails.append(f"constraints.{key}={out['constraints'].get(key)} 期望 {val}")

                for key, val in exp.get("memory", {}).items():
                    ok = same(out["constraints"].get(key), val)
                    m["memory_recall"].append(ok)
                    ok or fails.append(f"memory.{key}={out['constraints'].get(key)} 期望 {val}")

                if "relevant" in exp:
                    got = set(out.get("candidates", []))
                    rec = len(got & set(exp["relevant"])) / len(exp["relevant"])
                    m["retrieval_recall"].append(rec)
                    rec == 1 or fails.append(f"recall={rec:.2f}")

                if "tools" in exp:
                    called = {e["tool"] for e in events if e["type"] == "tool"}
                    all_ok = all(e["ok"] for e in events if e["type"] == "tool")
                    ok = set(exp["tools"]) <= called and all_ok
                    m["tool_call_accuracy"].append(ok)
                    ok or fails.append(f"tools={sorted(called)} 期望包含 {exp['tools']}")

                if "relaxed" in exp:
                    ok = same(out.get("relaxed"), exp["relaxed"])
                    m["replan_accuracy"].append(ok)
                    ok or fails.append(f"relaxed={out.get('relaxed')} 期望 {exp['relaxed']}")

                shown = out.get("shown", []) if out["route"] in ("recommend", "caveat") else []
                for pid in shown:
                    ok = hard_ok(pid, out, catalog)
                    m["hard_constraint_satisfaction"].append(ok)
                    ok or fails.append(f"{pid} 违反硬约束")
                for pid in exp.get("shown_exclude", []):
                    if pid in shown:
                        fails.append(f"{pid} 不应被推荐")
                for b in exp.get("shown_brands_exclude", []):
                    if any(catalog[p].brand == b for p in shown):
                        fails.append(f"推荐里出现了排除品牌 {b}")
                if "shown_brands_only" in exp and any(catalog[p].brand not in exp["shown_brands_only"] for p in shown):
                    fails.append("推荐里出现了限定之外的品牌")
                if "shown_categories" in exp and sorted({catalog[p].category for p in shown}) != sorted(exp["shown_categories"]):
                    fails.append(f"推荐的品类 {sorted({catalog[p].category for p in shown})} 期望 {exp['shown_categories']}")
                if "todos_completed" in exp:
                    todos = out.get("todos", [])
                    ok = len(todos) == exp["todos_completed"] and all(t["status"] == "completed" for t in todos)
                    ok or fails.append(f"todos={[(t['content'], t['status']) for t in todos]} 期望 {exp['todos_completed']} 项全部完成")
                if exp.get("cheaper_than_prev_top") and prev_top_price is not None:
                    prices = [true_price(catalog[p]) for p in shown]
                    if not prices or max(prices) >= prev_top_price:
                        fails.append(f"没有比上一轮首推（{prev_top_price} 元）更便宜")

                turn_ok = not fails
                m["turn_success"].append(turn_ok)
                for tag in case.get("tags", []):
                    by_tag[tag].append(turn_ok)
                by_cat[out["constraints"].get("category") or "（无品类）"].append(turn_ok)
                case_ok &= turn_ok
                if not turn_ok:
                    failed.append(
                        {
                            "case_id": case["id"],
                            "tags": case.get("tags", []),
                            "run": run_idx,
                            "skill": out.get("skill"),
                            "route": out["route"],
                            "response": out.get("response", ""),
                            "turn": out["turn"],
                            "user": turn["user"],
                            "failures": fails,
                            "attribution": attribute(out["trace"], out["turn"], fails),
                            "trace": events,
                        }
                    )
                if shown:
                    prev_top_price = true_price(catalog[shown[0]])
            case_runs[case["id"]].append(case_ok)
            # 前 3 个用例的每一轮都是主循环异常：环境 / 接口问题，继续跑只是浪费时间和钱
            if model is not None and run_idx == 0 and len(case_runs) == 3 and len(failed) == len(m["turn_success"]):
                errs = {e.get("error", "") for f in failed for e in f["trace"] if e["type"] == "turn" and e.get("status") == "error"}
                if errs and all(f["attribution"] == "exception@loop" for f in failed):
                    raise SystemExit("前 3 个用例每一轮都报错，停止评测。错误：\n  " + "\n  ".join(sorted(errs)))

    summary = {
        "case_file": args.cases,
        "parser": type(parser).__name__ if parser else "rules",
        "model": model.name if model else "rules",
        "ablate": sorted(ablate),
        "skill_library": str(getattr(args, "skill_library", None) or "default"),
        "k": args.k,
        "cases": len(cases),
        "turns": len(m["turn_success"]) // args.k,
        "metrics": {
            "检索召回 retrieval_recall": round(mean(m["retrieval_recall"]), 4) if m["retrieval_recall"] else None,
            "硬约束满足率 hard_constraint_satisfaction": rate(m["hard_constraint_satisfaction"]),
            "约束抽取准确率 constraint_extraction": rate(m["constraint_extraction"]),
            "工具调用正确率 tool_call_accuracy": rate(m["tool_call_accuracy"]),
            "跨轮记忆召回 memory_recall": rate(m["memory_recall"]),
            "重规划正确率 replan_accuracy": rate(m["replan_accuracy"]),
            "路由准确率 route_accuracy": rate(m["route_accuracy"]),
            "单轮成功率 turn_success": rate(m["turn_success"]),
            "端到端任务成功率 pass@1": round(mean(mean(v) for v in case_runs.values()), 4),
            f"稳定性 pass^{args.k}": rate([all(v) for v in case_runs.values()]),
        },
        "latency_ms": {
            "end_to_end_p50": round(median(e2e_lat), 2),
            "end_to_end_p95": round(p95(e2e_lat), 2),
            "per_component_p50": {k: round(median(v), 3) for k, v in node_lat.items()},
        },
        "cost": {
            "avg_window_tokens": round(mean(window_tokens)) if window_tokens else 0,
            "max_window_tokens": max(window_tokens, default=0),
            "compactions": compactions,
            "llm_usage": dict(getattr(parser, "usage", {}) or {}),
        },
        "by_dimension": {
            "按能力标签 tag": {k: {"n": len(v), "turn_success": rate(v)} for k, v in sorted(by_tag.items())},
            "按品类 category": {k: {"n": len(v), "turn_success": rate(v)} for k, v in sorted(by_cat.items())},
        },
        "failures_by_stage": dict(_count(f["attribution"] for f in failed)),
        # 主循环异常：按错误信息去重计数，直接告诉你是不是环境 / 接口问题，而不是模型能力问题
        "loop_errors": dict(_count(
            e.get("error", "") for f in failed for e in f["trace"] if e["type"] == "turn" and e.get("status") == "error"
        )),
    }

    stem = Path(args.cases).stem + (f"__no_{'_'.join(sorted(ablate))}" if ablate else "")
    if getattr(args, "skill_library", None):
        stem += f"__skills_{Path(args.skill_library).name}"
    if getattr(args, "out_suffix", ""):
        stem += f"__{args.out_suffix}"
    out_dir = ROOT / "eval" / "results" / stem
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(out_dir / "failed_traces.jsonl", "w", encoding="utf-8") as f:
        for rec in failed:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    return summary


def _count(xs):
    d = defaultdict(int)
    for x in xs:
        d[x] += 1
    return d


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=1, help="每个用例重复次数，用于计算 pass^k")
    ap.add_argument("--llm", action="store_true", help="使用 LLM 解析器（需要 LLM_API_KEY）")
    ap.add_argument("--cases", default="cases.jsonl", help="eval/ 下的用例文件，如 cases_hard.jsonl")
    ap.add_argument("--hybrid", action="store_true", help="规则优先、搞不定才调 LLM（需要 LLM_API_KEY）")
    ap.add_argument("--ablate", default="", help="逗号分隔：state,evidence,replan,memory")
    ap.add_argument("--model", default="rules", choices=["rules", "llm"], help="驱动主循环的模型")
    ap.add_argument("--skill-library", default=None, help="换一版 skill 目录（每个子目录一个 SKILL.md）")
    s = run(ap.parse_args())
    print(json.dumps(s, ensure_ascii=False, indent=2))
