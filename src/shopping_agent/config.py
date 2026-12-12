"""运行配置：从环境变量读取，方便在本地、评测和 Redis 之间切换。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    catalog_path: Path = PROJECT_ROOT / "data" / "products.json"
    # 模拟数据的快照日期。证据时效按它计算，保证评测结果可复现。
    snapshot_date: date = date(2026, 10, 1)
    stale_days: int = 30
    top_k: int = 5  # 检索阶段的候选池大小
    show_k: int = 3  # 最终展示给用户的商品数
    max_replans: int = 2
    max_steps: int = 30  # 主循环一轮最多调几次模型（加载 skill 也占一步；两个品类的计划大约 20 步）
    max_stop_retries: int = 1  # Stop 钩子拦下回复后，最多让模型重写几次
    agent_model: str = "rules"
    # 一轮结束后清理这一轮的工具调用和结果（先归档到 L0，可用 recall_context 取回），参考 Claude Code 的工具结果清理
    clear_tool_history: bool = True
    # 有没做完的待办、模型连续几步没更新时，往工具结果里塞一条提醒。learn-claude-code 用 3 步；
    # 购物的一项待办是一个品类的完整商品发现（约 5 步），3 步会在一项没做完时就催，所以用 6
    todo_nag_every: int = 6
    # 每一步给模型看哪些工具：skill = 核心工具 + 当前 skill 的工具（工具也渐进披露）；all = 全部
    tool_exposure: str = "skill"
    # 长期记忆什么时候写：sync = 一轮结束时同步写（评测、单测用，结果确定）；
    # deferred = 回复先返回，长期记忆进队列，回复后再写（HTTP 服务用，不拖慢回复）。用户明确说“记住……”的始终实时写
    memory_write: str = "sync"
    memory_dir: str | None = None  # 用户层、会话层记忆文件的落盘目录；不设只存内存

    @property
    def parallel_tools(self) -> bool:
        """通用 harness 用的名字：同一步里的工具调用能不能并行。"""
        return self.parallel_evidence  # rules：规则策略驱动主循环；llm：大模型驱动（需要 LLM_API_KEY）
    min_confidence: float = 0.75  # 低于该值走“带提示推荐”
    # 上下文预算：固定注入（状态）+ 对话历史超过 budget × 0.8 就压缩，压到约 budget × 0.4
    context_budget_tokens: int = 2000
    # 证据聚合：多个候选的详情用 asyncio 并行拉取，最多 tool_concurrency 个同时在跑
    parallel_evidence: bool = True
    tool_concurrency: int = 8
    # tool 的下游调用：超时、重试（只读 tool 才重试）、指数退避的基数、模拟下游时延（压测用）
    tool_timeout_ms: int = 2000
    tool_retries: int = 1
    tool_backoff_ms: float = 20.0
    detail_latency_ms: float = 0.0
    session_dir: str | None = None  # 会话日志（JSONL）落盘目录；不设只存内存
    redis_url: str | None = None
    llm_api_key: str | None = None
    llm_base_url: str | None = None
    llm_model: str = "qwen-plus"


def load_settings() -> Settings:
    return Settings(
        redis_url=os.getenv("REDIS_URL") or None,
        session_dir=os.getenv("SESSION_DIR") or None,
        agent_model=os.getenv("AGENT_MODEL", "rules"),
        tool_exposure=os.getenv("TOOL_EXPOSURE", "skill"),
        memory_write=os.getenv("MEMORY_WRITE", "sync"),
        memory_dir=os.getenv("MEMORY_DIR") or None,
        llm_api_key=os.getenv("LLM_API_KEY") or None,
        llm_base_url=os.getenv("LLM_BASE_URL") or None,
        llm_model=os.getenv("LLM_MODEL", "qwen-plus"),
        context_budget_tokens=int(os.getenv("CONTEXT_BUDGET_TOKENS", "2000")),
        parallel_evidence=os.getenv("PARALLEL_EVIDENCE", "1") != "0",
        detail_latency_ms=float(os.getenv("DETAIL_LATENCY_MS", "0")),
        tool_timeout_ms=int(os.getenv("TOOL_TIMEOUT_MS", "2000")),
        tool_retries=int(os.getenv("TOOL_RETRIES", "1")),
    )
