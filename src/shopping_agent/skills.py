"""Skills：参考 Claude Code 的 Agent Skills，每个 skill 是一个 SKILL.md。

    skill_library/<name>/SKILL.md
    ---
    name: product_compare
    description: 什么时候用这个 skill（一句话）
    allowed-tools: get_product_detail, verify_evidence, compare_products
    ---
    正文：给模型的操作说明

渐进加载（progressive disclosure）：系统提示里只放每个 skill 的 name 和 description；
模型判断要用哪个 skill 时调用 `load_skill`，这时才把正文加载进上下文，同时可用工具切换成 allowed-tools。
skill 的工具依赖是强制的：PreToolUse 钩子（tools.skill_allowlist_hook）会拒绝白名单之外的调用。

和 Claude Code 的一个区别：Claude Code 里 allowed-tools 是“免确认就能用的工具”，这里是“只能用这些工具”
（加上 update_shopping_state 和 load_skill 两个会话工具），因为导购场景里乱调下游比多问一次更糟。

代码里只保留 SKILL.md 表达不了的东西：
- match：规则策略（model.RulePolicy）选 skill 的条件，按优先级从上往下匹配第一个；大模型驱动时不用它，
  模型自己读 description 来选；
- intent：下游判定用的意图标记。

6 个 skill（优先级从高到低）：

| skill | 使用条件 | 依赖的 tool |
| --- | --- | --- |
| safety_guard 安全拦截 | 套话类意图（实际在 UserPromptSubmit 钩子里就拦下了） | 无 |
| budget_refine 相对约束 | “有没有更便宜的”，且上一轮展示过商品、已知品类 | search / detail / verify / show_products |
| product_compare 商品对比 | 要对比，且指代解析出至少 2 个商品 | detail / verify / compare |
| product_detail 单品追问 | 追问某一个商品，且指代解析出来了 | detail / verify |
| product_discovery 商品发现 | 要找商品，且知道品类 | search / detail / verify / show_products |
| clarify_need 需求澄清 | 以上都不满足：没有品类，或“第二个”指不到商品 | 无 |
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

LIBRARY = Path(__file__).resolve().parent / "skill_library"

# 不属于任何 skill、随时可用的会话工具
CORE_TOOLS = ("update_shopping_state", "load_skill")


@dataclass(frozen=True)
class SkillInput:
    """规则策略选择 skill 时看的信息，全部来自本轮解析结果和结构化状态。"""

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
    tools: tuple[str, ...]
    instructions: str = field(repr=False)
    match: Callable[[SkillInput], bool] = field(repr=False)
    intent: str = "search"
    when: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "title": self.title,
            "description": self.description,
            "when": self.when,
            "allowed_tools": list(self.tools),
        }


def parse_skill_md(text: str) -> tuple[dict[str, str], str]:
    """解析 SKILL.md：--- 包起来的 frontmatter（key: value）+ 正文。"""
    if not text.startswith("---"):
        raise ValueError("SKILL.md must start with frontmatter")
    _, front, body = text.split("---", 2)
    meta = {}
    for line in front.strip().splitlines():
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip()
    return meta, body.strip()


# 代码部分：优先级（列表顺序）、规则策略的匹配条件、意图标记、中文标题
_RULES: list[tuple[str, str, str, str, Callable[[SkillInput], bool]]] = [
    ("safety_guard", "安全拦截", "guard", "privacy.guard_reason(query) 命中", lambda x: x.guard_reason is not None),
    ("budget_refine", "相对约束", "search", "parse.cheaper 且上一轮展示过商品、已知品类",
     lambda x: x.cheaper and x.has_shown and bool(x.category)),
    ("product_compare", "商品对比", "compare", "intent=compare 且指代解析出 ≥ 2 个商品",
     lambda x: x.intent == "compare" and len(x.focus) >= 2),
    ("product_detail", "单品追问", "detail", "intent=detail 且指代解析出 1 个商品",
     lambda x: x.intent == "detail" and len(x.focus) >= 1),
    ("product_discovery", "商品发现", "search", "intent=search 且已知品类",
     lambda x: x.intent == "search" and bool(x.category)),
    ("clarify_need", "需求澄清", "clarify", "兜底：以上都不满足", lambda x: True),
]


def load_skills(library: Path = LIBRARY) -> dict[str, SkillSpec]:
    out = {}
    for name, title, intent, when, match in _RULES:
        meta, body = parse_skill_md((library / name / "SKILL.md").read_text(encoding="utf-8"))
        if meta.get("name") != name:
            raise ValueError(f"{name}/SKILL.md declares name={meta.get('name')!r}")
        tools = tuple(t.strip() for t in meta.get("allowed-tools", "").split(",") if t.strip())
        out[name] = SkillSpec(name, title, meta["description"], tools, body, match, intent, when)
    return out


SKILLS: dict[str, SkillSpec] = load_skills()


def allowed_tools(skill: str | None) -> frozenset[str]:
    """当前可用的工具：两个会话工具 + 已加载 skill 声明的工具。还没加载 skill 时只能先更新状态、加载 skill。"""
    extra = SKILLS[skill].tools if skill in SKILLS else ()
    return frozenset(CORE_TOOLS) | frozenset(extra)


def skill_catalog() -> str:
    """放进系统提示的 skill 列表：只有名字和描述（渐进加载的第一层）。"""
    return "\n".join(f"- {s.name}：{s.description}" for s in SKILLS.values())


def select_skill(x: SkillInput) -> tuple[SkillSpec, str | None]:
    """规则策略用：按优先级选第一个匹配的 skill。返回 (skill, 选中 clarify 时的原因)。"""
    for spec in SKILLS.values():
        if spec.match(x):
            reason = None
            if spec.name == "clarify_need":
                reason = "unresolved_reference" if x.intent in ("compare", "detail") or x.refs else "missing_category"
            return spec, reason
    raise AssertionError("clarify_need always matches")


def check_registry(tool_names: set[str]) -> None:
    """每个 skill 依赖的 tool 都必须已注册。启动时检查，避免运行时才发现拼错。"""
    for spec in SKILLS.values():
        missing = set(spec.tools) - tool_names
        if missing:
            raise ValueError(f"skill {spec.name} depends on unregistered tools: {sorted(missing)}")
