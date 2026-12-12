"""失败恢复策略：什么时候 Retry、什么时候 Re-plan、什么时候 Clarify、什么时候兜底。

三种动作解决的是三类不同的问题，判断依据完全不同：

| 动作 | 解决什么 | 判断依据 | 谁来做 |
| --- | --- | --- | --- |
| Retry | 下游**暂时**不可用 | tool 返回 timeout / unavailable，且 tool 是只读的 | tool 网关（tools.acall_tool） |
| Re-plan | 条件**太严**，找不到商品 | 检索和证据都成功了，但没有可推荐的商品，且还有软约束可放宽 | 模型（规则策略按 decide() 的结论）重新检索 |
| Clarify | 信息**不够**，没法动手 | 没有品类；“第二个”指不到商品 | 第一步：规则策略用 skills.select_task 判断，大模型自己判断（不加载 skill，直接问） |
| Fallback | 以上都做不了 | 服务重试后仍失败；或硬约束下确实没有商品 | 模型给最终回复；路由由 render.classify_outcome 判定 |

最容易混的是 Retry 和 Re-plan：服务挂了的时候候选池也是空的，看起来和“条件太严”一样。
如果按空结果去放宽约束，会对用户说“没有符合条件的商品”，这是错误信息，也违背了
“硬约束不自动放宽”的原则（见 docs/bad_cases.md 的 Bad Case 1）。所以 decide() 先看
本轮 tool 有没有失败，再看结果是不是空的。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


# 工具失败的分类和重试规则是所有领域共用的，放在通用 harness 里
from agent_harness.errors import RETRYABLE, SERVICE_FAILURES, ToolErrorKind, backoff_ms, should_retry  # noqa: E402,F401


class Action(str, Enum):
    PROCEED = "proceed"
    REPLAN = "replan"
    CLARIFY = "clarify"
    GUARD = "guard"
    FALLBACK = "fallback"


@dataclass(frozen=True)
class Situation:
    """规则策略做决定时看的全部信息。都来自结构化状态（PostToolUse 钩子记录的候选、证据、失败）。"""

    task: str  # discover | refine | detail | compare | clarify | guard（见 skills.select_task）
    usable: int  # 证据层校验通过、可以推荐的商品数
    candidates: int  # 检索得到的候选数
    tool_failures: tuple[str, ...] = ()  # 本轮失败的 tool 调用的 error_kind（已经重试过）
    focus_missing: bool = False  # 对比 / 追问时，指代的商品有没有拿不到证据的
    next_relaxation: str | None = None
    replan_count: int = 0
    max_replans: int = 2
    clarify_reason: str | None = None


@dataclass(frozen=True)
class Decision:
    action: Action
    reason: str
    detail: dict = field(default_factory=dict)


def decide(s: Situation) -> Decision:
    if s.task == "guard":
        return Decision(Action.GUARD, "probing_intent")
    if s.task == "clarify":
        return Decision(Action.CLARIFY, s.clarify_reason or "missing_slot")

    service_failed = any(ToolErrorKind(k) in SERVICE_FAILURES for k in s.tool_failures)

    if s.task in ("compare", "detail"):
        if not s.focus_missing:
            return Decision(Action.PROCEED, "evidence_complete")
        return Decision(Action.FALLBACK, "service_unavailable" if service_failed else "product_not_found")

    # discover / refine
    if s.usable > 0:
        return Decision(Action.PROCEED, "has_usable_candidates", {"partial_tool_failures": len(s.tool_failures)})
    if service_failed:
        # 候选为空是因为服务失败，不是条件太严：不放宽约束，如实告诉用户
        return Decision(Action.FALLBACK, "service_unavailable", {"tool_failures": list(s.tool_failures)})
    if s.next_relaxation and s.replan_count < s.max_replans:
        return Decision(Action.REPLAN, "no_usable_candidate", {"relax": s.next_relaxation})
    return Decision(Action.FALLBACK, "no_match_under_hard_constraints")
