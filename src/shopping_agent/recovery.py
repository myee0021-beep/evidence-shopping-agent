"""失败恢复策略：什么时候 Retry、什么时候 Re-plan、什么时候 Clarify、什么时候兜底。

三种动作解决的是三类不同的问题，判断依据完全不同：

| 动作 | 解决什么 | 判断依据 | 谁来做 |
| --- | --- | --- | --- |
| Retry | 下游**暂时**不可用 | tool 返回 timeout / unavailable，且 tool 是只读的 | tool 网关（tools.acall_tool） |
| Re-plan | 条件**太严**，找不到商品 | 检索和证据都成功了，但没有可推荐的商品，且还有软约束可放宽 | 模型（规则策略按 decide() 的结论）重新检索 |
| Clarify | 信息**不够**，没法动手 | 没有品类；“第二个”指不到商品 | 选 skill 时（规则策略用 skills.select_skill，大模型读 SKILL.md 的 description） |
| Fallback | 以上都做不了 | 服务重试后仍失败；或硬约束下确实没有商品 | 模型给最终回复；路由由 render.classify_outcome 判定 |

最容易混的是 Retry 和 Re-plan：服务挂了的时候候选池也是空的，看起来和“条件太严”一样。
如果按空结果去放宽约束，会对用户说“没有符合条件的商品”，这是错误信息，也违背了
“硬约束不自动放宽”的原则（见 docs/bad_cases.md 的 Bad Case 1）。所以 decide() 先看
本轮 tool 有没有失败，再看结果是不是空的。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class ToolErrorKind(str, Enum):
    INVALID_ARGS = "invalid_args"  # 参数不合法。重试也一样；LLM 编排时把错误回传给模型改参数
    NOT_FOUND = "not_found"  # 业务错误（商品不存在）。重试也一样
    TIMEOUT = "timeout"  # 下游超时。只读 tool 可以重试
    UNAVAILABLE = "unavailable"  # 连接失败、限流、5xx。只读 tool 可以重试
    FORBIDDEN = "forbidden"  # 当前 skill 没有声明这个 tool。编排 bug，不调用
    UNKNOWN_TOOL = "unknown_tool"
    INTERNAL = "internal"  # 其他异常，多半是代码 bug，重试结果一样


RETRYABLE = frozenset({ToolErrorKind.TIMEOUT, ToolErrorKind.UNAVAILABLE})
# 这些失败说明“服务有问题”，而不是“没有符合条件的商品”
SERVICE_FAILURES = frozenset({ToolErrorKind.TIMEOUT, ToolErrorKind.UNAVAILABLE, ToolErrorKind.INTERNAL})


def should_retry(kind: ToolErrorKind, idempotent: bool, attempt: int, max_attempts: int) -> bool:
    """tool 层的重试判断：只有暂时性错误、只有只读 tool、次数没用完才重试。

    加购、下单这类写操作即使超时也不自动重试：超时不代表没执行，重试可能重复下单。
    """
    return kind in RETRYABLE and idempotent and attempt < max_attempts


def backoff_ms(attempt: int, base_ms: float, cap_ms: float = 500.0, jitter: float = 0.5) -> float:
    """指数退避 + 抖动：第 n 次重试前等 base × 2^(n-1)，封顶 cap，再乘 [1 - jitter, 1] 的随机系数。

    抖动是为了避免下游恢复的瞬间，所有调用方同时重试又把它打挂。
    """
    import random

    raw = min(cap_ms, base_ms * (2 ** (attempt - 1)))
    return raw * (1 - jitter * random.random())


class Action(str, Enum):
    PROCEED = "proceed"
    REPLAN = "replan"
    CLARIFY = "clarify"
    GUARD = "guard"
    FALLBACK = "fallback"


@dataclass(frozen=True)
class Situation:
    """规则策略做决定时看的全部信息。都来自结构化状态（PostToolUse 钩子记录的候选、证据、失败）。"""

    skill: str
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
    if s.skill == "safety_guard":
        return Decision(Action.GUARD, "probing_intent")
    if s.skill == "clarify_need":
        return Decision(Action.CLARIFY, s.clarify_reason or "missing_slot")

    service_failed = any(ToolErrorKind(k) in SERVICE_FAILURES for k in s.tool_failures)

    if s.skill in ("product_compare", "product_detail"):
        if not s.focus_missing:
            return Decision(Action.PROCEED, "evidence_complete")
        return Decision(Action.FALLBACK, "service_unavailable" if service_failed else "product_not_found")

    # product_discovery / budget_refine
    if s.usable > 0:
        return Decision(Action.PROCEED, "has_usable_candidates", {"partial_tool_failures": len(s.tool_failures)})
    if service_failed:
        # 候选为空是因为服务失败，不是条件太严：不放宽约束，如实告诉用户
        return Decision(Action.FALLBACK, "service_unavailable", {"tool_failures": list(s.tool_failures)})
    if s.next_relaxation and s.replan_count < s.max_replans:
        return Decision(Action.REPLAN, "no_usable_candidate", {"relax": s.next_relaxation})
    return Decision(Action.FALLBACK, "no_match_under_hard_constraints")
