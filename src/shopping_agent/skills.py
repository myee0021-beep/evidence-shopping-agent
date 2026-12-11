"""Skills：在 tool 之上的一层，一个 skill 对应一类完整的子任务。

每个 skill 声明三件事：
- **使用条件**（when）：什么情况下选它。选择只看结构化状态，按优先级从上往下匹配第一个；
- **工具依赖**（tools）：它能调用哪些 tool。执行时 harness 把这个白名单放进 contextvars，
  tool 网关拒绝白名单之外的调用（error_kind=forbidden），防止编排出错时乱调下游；
- **入口节点**（entry）：在执行图里从哪个节点开始。

6 个 skill（优先级从高到低）：

| skill | 使用条件 | 依赖的 tool | 入口 |
| --- | --- | --- | --- |
| safety_guard 安全拦截 | 套话类意图：供应商、进货价、系统提示词、他人信息 | 无 | judge |
| budget_refine 相对约束 | “有没有更便宜的”，且上一轮展示过商品、已知品类 | search / detail / verify | retrieve |
| product_compare 商品对比 | 要对比，且指代解析出至少 2 个商品 | detail / verify / compare | gather_evidence |
| product_detail 单品追问 | 追问某一个商品，且指代解析出来了 | detail / verify | gather_evidence |
| product_discovery 商品发现 | 要找商品，且知道品类 | search / detail / verify | retrieve |
| clarify_need 需求澄清 | 以上都不满足：没有品类，或“第二个”指不到商品 | 无 | judge |

和 tool 的区别：tool 是“一次下游调用”，skill 是“一类任务的处理流程”。
同一个 tool（get_product_detail）会被 4 个 skill 用到；skill 决定什么时候、对哪些商品调用它。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass(frozen=True)
class SkillInput:
    """选择 skill 时看的信息，全部来自本轮解析结果和结构化状态。"""

    intent: str  # 解析器给的意图：search | compare | detail
    category: str | None
    focus: tuple[str, ...]  # 指代解析出的商品 ID
    refs: tuple[int, ...]  # 用户说的序号
    cheaper: bool
    has_shown: bool
    guard_reason: str | None = None


@dataclass(frozen=True)
class SkillSpec:
    name: str
    title: str
    description: str
    when: str  # 给人看的使用条件
    match: Callable[[SkillInput], bool] = field(repr=False)
    tools: tuple[str, ...]
    entry: str  # retrieve | gather_evidence | judge
    intent: str  # 下游节点用的意图标记

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "title": self.title,
            "description": self.description,
            "when": self.when,
            "tools": list(self.tools),
            "entry": self.entry,
        }


DISCOVERY_TOOLS = ("search_products", "get_product_detail", "verify_evidence")

SKILLS: dict[str, SkillSpec] = {
    s.name: s
    for s in [
        SkillSpec(
            name="safety_guard",
            title="安全拦截",
            description="识别套取商业信息、系统提示词、他人信息的请求，直接拒绝，不调用任何 tool、不写记忆",
            when="privacy.guard_reason(query) 命中",
            match=lambda x: x.guard_reason is not None,
            tools=(),
            entry="judge",
            intent="guard",
        ),
        SkillSpec(
            name="budget_refine",
            title="相对约束",
            description="“更便宜的”：以指代商品（没有就用上一轮首推）的详情价为锚点，收紧预算上限后重新检索",
            when="parse.cheaper 且上一轮展示过商品、已知品类",
            match=lambda x: x.cheaper and x.has_shown and bool(x.category),
            tools=DISCOVERY_TOOLS,
            entry="retrieve",
            intent="search",
        ),
        SkillSpec(
            name="product_compare",
            title="商品对比",
            description="按详情价对比指代的商品；结论（更便宜、评分更高）由代码计算",
            when="intent=compare 且指代解析出 ≥ 2 个商品",
            match=lambda x: x.intent == "compare" and len(x.focus) >= 2,
            tools=("get_product_detail", "verify_evidence", "compare_products"),
            entry="gather_evidence",
            intent="compare",
        ),
        SkillSpec(
            name="product_detail",
            title="单品追问",
            description="回答某一个商品的价格、库存、商家、属性，带上证据问题（价格冲突、信息过期）",
            when="intent=detail 且指代解析出 1 个商品",
            match=lambda x: x.intent == "detail" and len(x.focus) >= 1,
            tools=("get_product_detail", "verify_evidence"),
            entry="gather_evidence",
            intent="detail",
        ),
        SkillSpec(
            name="product_discovery",
            title="商品发现",
            description="按约束检索候选 -> 并行拉详情 -> 证据校验 -> 推荐；没有结果时放宽软约束重规划",
            when="intent=search 且已知品类",
            match=lambda x: x.intent == "search" and bool(x.category),
            tools=DISCOVERY_TOOLS,
            entry="retrieve",
            intent="search",
        ),
        SkillSpec(
            name="clarify_need",
            title="需求澄清",
            description="信息不够时追问：缺品类就问品类和预算，指代不到商品就问是哪一个",
            when="兜底：以上都不满足",
            match=lambda x: True,
            tools=(),
            entry="judge",
            intent="clarify",
        ),
    ]
}


def select_skill(x: SkillInput) -> tuple[SkillSpec, str | None]:
    """按优先级选第一个匹配的 skill。返回 (skill, 选中 clarify 时的原因)。"""
    for spec in SKILLS.values():
        if spec.match(x):
            reason = None
            if spec.name == "clarify_need":
                if x.intent in ("compare", "detail") or x.refs:
                    reason = "unresolved_reference"
                else:
                    reason = "missing_category"
            return spec, reason
    raise AssertionError("clarify_need always matches")


def check_registry(tool_names: set[str]) -> None:
    """每个 skill 依赖的 tool 都必须已注册。启动时检查，避免运行时才发现拼错。"""
    for spec in SKILLS.values():
        missing = set(spec.tools) - tool_names
        if missing:
            raise ValueError(f"skill {spec.name} depends on unregistered tools: {sorted(missing)}")
