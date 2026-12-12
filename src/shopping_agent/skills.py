"""Skills：6 个业务 SOP，分两层；ReAct 主循环里按需加载（渐进式披露）。

核心是 ReAct：模型每一步看上一步的结果，决定下一步加载哪个 skill、调哪个工具。skill 不是固定流水线里的一站，
而是“做这类事的 SOP + 能用的工具”：系统提示里只放 name + description，用到时 `load_skill` 加载正文，
同时可用工具切换成它声明的那些；PreToolUse 钩子（skill_allowlist_hook）拒绝白名单之外的调用。
一句话里有多个需求时才触发 Plan（todo_write + 每几步不更新就提醒回看），计划本身也是循环里的一个工具。

| 层 | skill | SOP | 依赖的 tool |
| --- | --- | --- | --- |
| 信息获取与理解 | product_discovery 商品发现 | 需求 -> 约束 -> 召回候选；放宽软约束重找；找最接近的 | search_products |
| 信息获取与理解 | product_profiling 商品信息聚合 | 并行拉详情 / 实时价 / 库存，规格单位归一化 | get_product_detail, get_price, get_stock |
| 信息获取与理解 | review_insight 评价分析 | 评论 -> 优点、高频痛点、原文出处 | get_reviews |
| 分析与决策 | product_filtering 商品筛选 | 硬约束确定性过滤 + 证据置信度 | verify_evidence, filter_by_attributes |
| 分析与决策 | product_comparison 商品对比 | 多商品按同一组维度对齐，给差异 | compare_products |
| 分析与决策 | product_recommendation 商品推荐 | 排序 + 带证据的理由 + 展示 | rank_products, show_products |

不是 skill 的：
- 追问澄清：信息不够（没有品类、“第二个”指不到商品）时模型不调工具直接问；
- 安全拦截：入口门控（UserPromptSubmit）就拦下了，不进主循环；
- 购物状态 / 长期记忆：会话工具 `update_shopping_state` 和记忆服务管理，任何时候都能用，不包装成 skill。

常见任务一般会依次用到哪些 skill（SOP_HINT，写进系统提示当参考，不是强制顺序）：

| 任务 | 常见顺序 |
| --- | --- |
| 找商品 | discovery -> profiling -> filtering -> review_insight -> recommendation（过滤完没有可推荐的，回到 discovery 放宽） |
| 更便宜的 | 先把预算改成锚点价 - 1，再同上 |
| 问某一个 | profiling -> filtering -> review_insight |
| 对比 | profiling -> filtering -> review_insight -> comparison |
| 信息不够 | 不加载 skill，直接问 |

过滤放在评价分析前面：先用确定性规则砍掉不满足硬约束的，只给剩下的拉评论，省调用。
规则策略（model.RulePolicy）同样是一步一步看结果再决定下一步，用它跑评测、回归门禁和单测。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from agent_harness.skills import SkillLibrary, parse_skill_md  # noqa: F401  SKILL.md 的解析和加载是通用的

SKILL_DIR = Path(__file__).resolve().parent / "skill_library"

# 不属于任何 skill、随时可用的工具：更新购物状态、加载 skill、写待办
CORE_TOOLS = ("update_shopping_state", "load_skill", "todo_write")

# skill 的元数据：层、中文名。顺序就是系统提示里列出的顺序
LAYERS: list[tuple[str, str, str]] = [
    ("product_discovery", "信息获取与理解", "商品发现"),
    ("product_profiling", "信息获取与理解", "商品信息聚合"),
    ("review_insight", "信息获取与理解", "评价分析"),
    ("product_filtering", "分析与决策", "商品筛选"),
    ("product_comparison", "分析与决策", "商品对比"),
    ("product_recommendation", "分析与决策", "商品推荐"),
]

SOP_HINT = """常见任务一般会依次用到这些 skill（参考，不是固定流程；每一步看结果再决定下一步）：
- 找商品：product_discovery -> product_profiling -> product_filtering -> review_insight -> product_recommendation
- 问某一个（“第二个怎么样”“最后一个”）：product_profiling -> product_filtering -> review_insight，不要重新检索、不要调 show_products
- 对比：product_profiling -> product_filtering -> review_insight -> product_comparison
- 更便宜的：先把预算上限改成上一轮首推的实时价 - 1（source: relative），再按找商品做
- 知道品类就直接找商品：只说了“不要某品牌”、没说预算也一样，不要先问预算和偏好；
  只有不知道品类、或“第二个”这类指代对不上时，才不加载 skill、直接问用户
- 加载过的 skill 这一轮内一直可用；已经知道接下来要用哪几个，可以在同一步里连续加载，省一次模型调用"""


@dataclass(frozen=True)
class SkillSpec:
    name: str
    layer: str
    title: str
    description: str
    tools: tuple[str, ...]
    instructions: str = field(repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "layer": self.layer, "title": self.title, "description": self.description,
                "allowed_tools": list(self.tools)}


def load_skills(directory: Path = SKILL_DIR) -> tuple[SkillLibrary, dict[str, SkillSpec]]:
    """加载一个版本的 skill 库。评测时可以指定别的目录，对比不同版本的 SKILL.md。"""
    library = SkillLibrary(directory, order=[name for name, _, _ in LAYERS])
    specs = {}
    for name, layer, title in LAYERS:
        sk = library[name]
        specs[name] = SkillSpec(name, layer, title, sk.description, sk.tools, sk.instructions)
    return library, specs


LIBRARY, SKILLS = load_skills()


def allowed_tools(skill: str | None) -> frozenset[str]:
    """当前可用的工具：核心工具 + 已加载 skill 声明的工具。还没加载 skill 时只能更新状态、加载 skill、写待办。"""
    return LIBRARY.allowed_tools(skill, CORE_TOOLS)


def skill_catalog() -> str:
    """放进系统提示的 skill 列表：只有名字和描述（渐进加载的第一层）。"""
    return LIBRARY.catalog()


# ---------- 规则策略判断任务类型（只决定第一步做什么，后面每一步看结果） ----------


@dataclass(frozen=True)
class TaskInput:
    """规则策略选任务时看的信息，全部来自本轮解析结果和结构化状态。"""

    intent: str  # 解析器给的意图：search | compare | detail
    category: str | None
    focus: tuple[str, ...]  # 指代解析出的商品 ID
    refs: tuple[int, ...]  # 用户说的序号
    cheaper: bool
    has_shown: bool


_TASK_RULES: list[tuple[str, str, Callable[[TaskInput], bool]]] = [
    ("refine", "parse.cheaper 且上一轮展示过商品、已知品类", lambda x: x.cheaper and x.has_shown and bool(x.category)),
    ("compare", "intent=compare 且指代解析出 ≥ 2 个商品", lambda x: x.intent == "compare" and len(x.focus) >= 2),
    ("detail", "intent=detail 且指代解析出 1 个商品", lambda x: x.intent == "detail" and len(x.focus) >= 1),
    ("discover", "intent=search 且已知品类", lambda x: x.intent == "search" and bool(x.category)),
    ("clarify", "兜底：以上都不满足", lambda x: True),
]


def select_task(x: TaskInput) -> tuple[str, str | None]:
    """按优先级选第一个匹配的任务。返回 (任务, 选中 clarify 时的原因)。"""
    for name, _, match in _TASK_RULES:
        if match(x):
            reason = None
            if name == "clarify":
                reason = "unresolved_reference" if x.intent in ("compare", "detail") or x.refs else "missing_category"
            return name, reason
    raise AssertionError("clarify always matches")


def check_registry(tool_names: set[str]) -> None:
    """每个 skill 依赖的 tool 都必须已注册。启动时检查，避免运行时才发现拼错。"""
    for spec in SKILLS.values():
        missing = set(spec.tools) - tool_names
        if missing:
            raise ValueError(f"skill {spec.name} depends on unregistered tools: {sorted(missing)}")
