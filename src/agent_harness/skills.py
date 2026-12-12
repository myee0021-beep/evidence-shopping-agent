"""Agent Skills（参考 Claude Code / pi / learn-claude-code s05）：每个 skill 是一个目录，里面一个 SKILL.md。

    <library>/<name>/SKILL.md
    ---
    name: <name>
    description: 什么时候用这个 skill（一句话，模型靠它选）
    allowed-tools: tool_a, tool_b
    ---
    正文：业务 SOP，给模型的操作说明

渐进加载（progressive disclosure）：系统提示里只放 name + description；模型调 load_skill 才把正文加载进来，
同时可用工具切换成 allowed-tools。这里 allowed-tools 是“只能用这些”，由 PreToolUse 门控强制。

skill 库可以有多个版本（不同目录），评测时用 --skill-library 切换，做版本对比和消融。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from .tools import Tool, ToolRegistry, require_session


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    tools: tuple[str, ...]
    instructions: str = field(repr=False)
    meta: dict[str, str] = field(default_factory=dict, repr=False)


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


class SkillLibrary:
    def __init__(self, directory: str | Path, order: list[str] | None = None):
        self.directory = Path(directory)
        names = order or sorted(p.parent.name for p in self.directory.glob("*/SKILL.md"))
        self.skills: dict[str, Skill] = {}
        for name in names:
            meta, body = parse_skill_md((self.directory / name / "SKILL.md").read_text(encoding="utf-8"))
            if meta.get("name") != name:
                raise ValueError(f"{name}/SKILL.md declares name={meta.get('name')!r}")
            tools = tuple(t.strip() for t in meta.get("allowed-tools", "").split(",") if t.strip())
            self.skills[name] = Skill(name, meta["description"], tools, body, meta)

    def __contains__(self, name: str) -> bool:
        return name in self.skills

    def __getitem__(self, name: str) -> Skill:
        return self.skills[name]

    def catalog(self) -> str:
        """系统提示里的 skill 列表：只有名字和描述（渐进加载的第一层）。"""
        return "\n".join(f"- {s.name}：{s.description}" for s in self.skills.values())

    def allowed_tools(self, skill: str | list[str] | tuple[str, ...] | None, core: tuple[str, ...] = ()) -> frozenset[str]:
        """可用的工具：核心工具 + 已加载 skill 声明的工具。传一个名字或一组名字（这一轮加载过的所有 skill）。"""
        names = [skill] if isinstance(skill, str) else list(skill or [])
        extra = {t for n in names if n in self.skills for t in self.skills[n].tools}
        return frozenset(core) | frozenset(extra)

    def check(self, registry: ToolRegistry) -> None:
        """每个 skill 依赖的工具都必须已注册。启动时检查，避免运行时才发现拼错。"""
        for s in self.skills.values():
            missing = set(s.tools) - set(registry.names())
            if missing:
                raise ValueError(f"skill {s.name} depends on unregistered tools: {sorted(missing)}")


class LoadSkillArgs(BaseModel):
    name: str = Field(description="skill 名，取值见系统提示里的 skill 列表")


def register_load_skill(registry: ToolRegistry, library: SkillLibrary, on_load=None) -> None:
    """注册 load_skill 工具：返回正文，并把当前 skill 记进会话状态（主循环据此切换工具白名单）。"""

    def load_skill(a: LoadSkillArgs, ctx: Any) -> dict[str, Any]:
        if a.name not in library:
            raise KeyError(f"unknown skill: {a.name}")
        sk = library[a.name]
        s = require_session()
        s["skill"] = sk.name
        s.setdefault("skills_used", [])
        if sk.name not in s["skills_used"]:
            s["skills_used"].append(sk.name)
        if on_load is not None:
            on_load(s, sk)
        return {"name": sk.name, "allowed_tools": list(sk.tools), "instructions": sk.instructions}

    registry.add(Tool(
        "load_skill", "加载一个 skill 的完整说明。加载后可用的工具切换成这个 skill 声明的那些",
        LoadSkillArgs, load_skill, downstream="SKILL.md", group="core", execution_mode="sequential",
        to_content=lambda r: r["instructions"],
    ))
