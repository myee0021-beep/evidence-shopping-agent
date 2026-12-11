"""文档和代码保持一致：tool 参数表、skill 列表。"""

from pathlib import Path

from shopping_agent.skills import SKILLS
from shopping_agent.tools import render_markdown

DOCS = Path(__file__).resolve().parents[1] / "docs"


def test_tools_table_matches_code():
    doc = (DOCS / "tools.md").read_text(encoding="utf-8")
    table = doc.split("<!-- tools-table:start -->")[1].split("<!-- tools-table:end -->")[0].strip()
    assert table == render_markdown(), "docs/tools.md 过期了：运行 python -m shopping_agent.tools 重新生成参数表"


def test_skills_doc_lists_every_skill_and_tool():
    doc = (DOCS / "skills.md").read_text(encoding="utf-8")
    for spec in SKILLS.values():
        assert f"`{spec.name}`" in doc
        for t in spec.tools:
            assert f"`{t}`" in doc
