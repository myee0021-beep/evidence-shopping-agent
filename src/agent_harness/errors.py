"""工具失败的分类和重试规则。所有领域共用，领域自己的“失败后怎么办”（重规划、兜底）写在领域模块里。"""

from __future__ import annotations

import random
from enum import Enum


class ToolErrorKind(str, Enum):
    INVALID_ARGS = "invalid_args"  # 参数不合法。重试也一样；把错误回传给模型改参数
    NOT_FOUND = "not_found"  # 业务错误（要的东西不存在）。重试也一样
    TIMEOUT = "timeout"  # 下游超时。只读工具可以重试
    UNAVAILABLE = "unavailable"  # 连接失败、限流、5xx。只读工具可以重试
    FORBIDDEN = "forbidden"  # 被 PreToolUse 门控拒绝（skill 白名单、权限、需要确认）
    UNKNOWN_TOOL = "unknown_tool"
    INTERNAL = "internal"  # 其他异常，多半是代码 bug，重试结果一样


RETRYABLE = frozenset({ToolErrorKind.TIMEOUT, ToolErrorKind.UNAVAILABLE})
# 这些失败说明“服务有问题”，而不是“没有结果”
SERVICE_FAILURES = frozenset({ToolErrorKind.TIMEOUT, ToolErrorKind.UNAVAILABLE, ToolErrorKind.INTERNAL})


def should_retry(kind: ToolErrorKind, idempotent: bool, attempt: int, max_attempts: int) -> bool:
    """只有暂时性错误、只有只读工具、次数没用完才重试。写操作超时不代表没执行，重试可能重复下单。"""
    return kind in RETRYABLE and idempotent and attempt < max_attempts


def backoff_ms(attempt: int, base_ms: float, cap_ms: float = 500.0, jitter: float = 0.5) -> float:
    """指数退避 + 抖动：第 n 次重试前等 base × 2^(n-1)，封顶 cap，再乘 [1 - jitter, 1] 的随机系数。"""
    raw = min(cap_ms, base_ms * (2 ** (attempt - 1)))
    return raw * (1 - jitter * random.random())
