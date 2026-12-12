"""通用 harness：不依赖购物的部分用一个玩具领域测；购物上的计划、提醒、记忆、skill 版本再单独测。"""

import shutil
from dataclasses import dataclass, replace

import pytest
from pydantic import BaseModel

from agent_harness.loop import Agent, AgentHooks
from agent_harness.memory_files import MemoryFiles
from agent_harness.model import AssistantMessage, ToolCallRequest
from agent_harness.permissions import confirmation_hook, permission_hook
from agent_harness.skills import SkillLibrary
from agent_harness.todo import TodoArgs, register_todo
from agent_harness.tools import ToolContext, ToolHooks, ToolRegistry, require_session, skill_allowlist_hook
from shopping_agent.catalog import load_catalog
from shopping_agent.config import load_settings
from shopping_agent.loop import build_agent
from shopping_agent.skills import SKILL_DIR
from shopping_agent.store import KVStore
from shopping_agent.understanding import split_subrequests

SETTINGS = replace(load_settings(), tool_backoff_ms=0)
CATALOG = load_catalog(SETTINGS.catalog_path)


@dataclass
class ToySettings:
    tool_timeout_ms: int = 1000
    tool_retries: int = 0
    tool_backoff_ms: float = 0
    tool_concurrency: int = 4
    parallel_tools: bool = True
    max_steps: int = 10
    max_stop_retries: int = 1
    todo_nag_every: int = 2


class Script:
    name = "script"

    def __init__(self, steps):
        self.steps, self.seen = list(steps), []

    async def complete(self, req):
        self.seen.append([dict(m) for m in req.messages])
        self.system = req.system
        step = self.steps.pop(0)
        if isinstance(step, str):
            return AssistantMessage(text=step)
        return AssistantMessage(tool_calls=[ToolCallRequest(f"c{req.step}{i}", n, a) for i, (n, a) in enumerate(step)])


class NoteArgs(BaseModel):
    text: str


def toy_agent(script, policy=None, hooks=None):
    """一个只有“记笔记 / 清空笔记”两个工具的领域：证明 harness 不依赖购物。"""
    reg = ToolRegistry()

    @reg.tool("add_note", "记一条笔记", NoteArgs, idempotent=False, execution_mode="sequential")
    def add_note(a, ctx):
        require_session().setdefault("notes", []).append(a.text)
        return "ok"

    class Empty(BaseModel):
        pass

    @reg.tool("clear_notes", "清空全部笔记", Empty, idempotent=False, execution_mode="sequential")
    def clear_notes(a, ctx):
        require_session()["notes"] = []
        return "cleared"

    register_todo(reg)
    before = [skill_allowlist_hook] + ([permission_hook(policy)] if policy else [])
    ctx = ToolContext(ToySettings(), reg, ToolHooks(before=before))
    return Agent(name="toy", model=script, tool_ctx=ctx, settings=ToySettings(), system_prompt="你是记笔记助手",
                 hooks=hooks or AgentHooks(user_prompt_submit=[confirmation_hook]))


def ask(agent, q, thread="t"):
    return agent.invoke({"user_id": "u", "query": q}, {"configurable": {"thread_id": thread}})


# ---------- 通用 harness ----------


def test_harness_runs_a_non_shopping_domain():
    out = ask(toy_agent(Script([[("add_note", {"text": "买牛奶"})], "记好了"])), "记一下买牛奶")
    assert out["notes"] == ["买牛奶"] and out["response"] == "记好了"
    assert [e["type"] for e in out["trace"]] == ["step", "tool", "step", "turn"]


def test_todo_only_one_in_progress():
    with pytest.raises(ValueError):
        TodoArgs(items=[{"content": "a", "status": "in_progress"}, {"content": "b", "status": "in_progress"}])


def test_todo_nag_after_n_steps_without_update():
    script = Script([
        [("todo_write", {"items": [{"content": "记牛奶", "status": "in_progress"}, {"content": "记鸡蛋"}]})],
        [("add_note", {"text": "牛奶"})],
        [("add_note", {"text": "鸡蛋"})],  # 两步没更新待办 -> 提醒
        "都记好了",
    ])
    out = ask(toy_agent(script), "记牛奶和鸡蛋")
    nagged = script.seen[3][-1]["content"]
    assert "<reminder>" in nagged and "记牛奶" in nagged
    assert any(e["type"] == "hook" and e["hook"] == "TodoNag" for e in out["trace"])


def test_permission_confirm_flow():
    policy = {"clear_notes": "confirm"}
    agent = toy_agent(Script([
        [("add_note", {"text": "a"})], "ok",
        [("clear_notes", {})], "要清空全部笔记吗？回复“确认”",
        [("clear_notes", {})], "已清空",
    ]), policy=policy)
    ask(agent, "记 a")
    out = ask(agent, "清空笔记")
    blocked = next(e for e in out["trace"] if e.get("tool") == "clear_notes" and e["turn"] == 2)
    assert blocked["error_kind"] == "forbidden" and out["notes"] == ["a"]
    out = ask(agent, "确认")
    assert out["notes"] == [] and out["response"] == "已清空"
    assert "pending_confirmation" not in out and out["confirmed_tools"] == []  # 用一次就失效


def test_permission_deny():
    agent = toy_agent(Script([[("clear_notes", {})], "做不到"]), policy={"clear_notes": "deny"})
    out = ask(agent, "清空")
    assert next(e for e in out["trace"] if e.get("tool") == "clear_notes")["error_kind"] == "forbidden"


def test_context_hooks_build_the_system_prompt():
    hooks = AgentHooks(context=[lambda s: f"## 当前笔记\n{s.get('notes', [])}", lambda s: None])
    script = Script(["好"])
    ask(toy_agent(script, hooks=hooks), "看看")
    assert script.system.startswith("你是记笔记助手") and "## 当前笔记" in script.system


def test_memory_files_layers_and_order(tmp_path):
    static = tmp_path / "static"
    (static / "global").mkdir(parents=True)
    (static / "project").mkdir()
    (static / "global" / "MEMORY.md").write_text("全局规则")
    (static / "project" / "shopping.md").write_text("购物 SOP")
    mf = MemoryFiles(static, tmp_path / "runtime", project="shopping")
    mf.write("user", "u1", "不看小米")
    mf.write("session", "t1", "聊过耳机")
    ctx = mf.context({"user_id": "u1", "thread_id": "t1"})
    assert ctx.index("全局规则") < ctx.index("购物 SOP") < ctx.index("不看小米") < ctx.index("聊过耳机")
    assert (tmp_path / "runtime" / "user" / "u1.md").read_text() == "不看小米"  # 落盘
    with pytest.raises(PermissionError):
        mf.write("global", "", "运行时不能改全局记忆")


# ---------- 购物 ----------


def test_split_subrequests():
    parts = split_subrequests("帮我挑一副500以内的降噪耳机，再来一把300以内的机械键盘")
    assert [(p.category, p.budget_max, p.features) for p in parts] == [("蓝牙耳机", 500, ["降噪"]), ("机械键盘", 300, [])]
    assert [p.budget_max for p in split_subrequests("耳机和键盘各500以内")] == [500, 500]
    assert len(split_subrequests("想买个500以内的蓝牙耳机，不要小米")) == 1


def test_rule_policy_plans_multi_category_requests():
    agent = build_agent(CATALOG, SETTINGS, KVStore(), None)
    out = ask(agent, "帮我挑一副500以内的降噪耳机，再来一把300以内的机械键盘")
    assert out["route"] == "recommend"
    assert {CATALOG[p].category for p in out["shown"]} == {"蓝牙耳机", "机械键盘"}
    assert [t["status"] for t in out["todos"]] == ["completed", "completed"]
    assert [r["category"] for r in out["plan_results"]] == ["蓝牙耳机", "机械键盘"]
    assert "【蓝牙耳机】" in out["response"] and "【机械键盘】" in out["response"]
    for pid in out["shown"]:  # 每个品类按自己的预算核验
        c = out["plan_constraints"][CATALOG[pid].category]
        assert out["evidence"][pid]["verified_price"] <= c["budget_max"]
    assert [it["ord"] for it in out["shown_snapshot"]["items"]] == list(range(1, len(out["shown"]) + 1))


def test_bare_tools_ablation_has_no_skills():
    agent = build_agent(CATALOG, SETTINGS, KVStore(), None, ablate=frozenset({"skills"}))
    assert "load_skill" not in {t["function"]["name"] for t in agent.tool_schemas}
    out = ask(agent, "想买个500以内的蓝牙耳机，不要小米")
    assert out["route"] == "recommend" and "load_skill" not in out["tools_called"]
    assert "可用的 skill" not in agent.build_system(out)


def test_skill_library_version_is_selectable(tmp_path):
    v2 = tmp_path / "skills_v2"
    shutil.copytree(SKILL_DIR, v2)
    md = v2 / "product_discovery" / "SKILL.md"
    md.write_text(md.read_text().replace("description: 用户要找商品", "description: 【v2】用户要找商品"))
    agent = build_agent(CATALOG, SETTINGS, KVStore(), None, skill_dir=v2)
    out = ask(agent, "想买个500以内的蓝牙耳机")
    assert "【v2】" in agent.build_system(out) and out["route"] == "recommend"
    assert SkillLibrary(v2)["product_discovery"].description.startswith("【v2】")


def test_user_memory_file_is_written_and_loaded_next_session(tmp_path):
    mf = MemoryFiles(None, tmp_path)
    agent = build_agent(CATALOG, SETTINGS, KVStore(), None, memory_files=mf)
    for q in ("耳机不要小米，500以内", "耳机还是不要小米"):  # 确认两次才进画像
        ask(agent, q, thread="a")
    assert "不看 小米" in (tmp_path / "user" / "u.md").read_text()
    new_session = agent.build_system({"user_id": "u", "thread_id": "b"})
    assert "### 用户" in new_session and "不看 小米" in new_session
