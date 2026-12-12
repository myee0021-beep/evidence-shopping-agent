"""评测工具：skill 版本对比、按维度拆分、门控拦截的归因、bad case 回流。"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

from harvest_badcases import accept, harvest  # noqa: E402
from run_eval import run  # noqa: E402

from shopping_agent.trace import attribute  # noqa: E402


def ns(**kw):
    base = dict(cases="cases.jsonl", k=1, llm=False, hybrid=False, ablate="", model="rules", skill_library=None, out_suffix="t")
    return SimpleNamespace(**(base | kw))


def test_by_dimension_breakdown():
    s = run(ns())
    dims = s["by_dimension"]
    assert dims["按能力标签 tag"]["跨轮记忆"]["turn_success"] == 1.0
    assert {"蓝牙耳机", "跑鞋"} <= set(dims["按品类 category"])


def test_skill_version_missing_tool_is_attributed_to_the_skill():
    s = run(ns(skill_library=str(ROOT / "eval/skill_versions/v0_no_verify")))
    assert s["metrics"]["单轮成功率 turn_success"] < 0.5
    top = max(s["failures_by_stage"], key=s["failures_by_stage"].get)
    assert top == "skill_or_permission@verify_evidence"


def test_attribution_prefers_blocked_tool_over_symptom():
    trace = [{"type": "tool", "turn": 1, "tool": "verify_evidence", "ok": False, "error_kind": "forbidden"},
             {"type": "turn", "turn": 1, "status": "ok"}]
    assert attribute(trace, 1, ["route=fallback 期望 recommend"]) == "skill_or_permission@verify_evidence"


def test_harvest_dedups_and_accept_requires_expect(tmp_path):
    rec = lambda cid, pid: {"case_id": cid, "turn": 1, "user": "q", "failures": [f"{pid} 违反硬约束"], "attribution": "evidence"}
    p = tmp_path / "f.jsonl"
    p.write_text("\n".join(json.dumps(rec(c, pid)) for c, pid in [("a", "E01"), ("b", "E02"), ("c", "E03")]))
    cands = harvest([p])
    assert len(cands) == 1 and cands[0]["same_problem_count"] == 3  # 商品 ID 不同、问题相同 -> 一条
    cands[0]["review"] = "accept"
    cp = tmp_path / "c.jsonl"
    cp.write_text(json.dumps(cands[0], ensure_ascii=False))
    try:
        accept(cp, tmp_path / "out.jsonl")
        raise AssertionError("expect 为空也被接受了")
    except SystemExit:
        pass
    cands[0]["turns"][0]["expect"] = {"route": "recommend"}
    cp.write_text(json.dumps(cands[0], ensure_ascii=False))
    assert accept(cp, tmp_path / "out.jsonl") == 1
