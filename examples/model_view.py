"""从模型的角度看一轮对话：它看到什么、怎么发出“加载 skill”、看到的工具结果长什么样。

    python examples/model_view.py                         # 默认问题
    python examples/model_view.py "第一个和第二个对比一下"  # 接着上一轮再问（同一会话）

面试被问“模型怎么告诉系统它要加载 skill”：模型在回复里返回一个**工具调用**（function calling），
名字是 load_skill、参数是 {"name": "..."}；主循环执行它，把 SKILL.md 正文作为工具结果放回对话，
同时把可用工具切换成这个 skill 声明的那些。下一步模型就能看到并调用这些工具了。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from shopping_agent.catalog import load_catalog  # noqa: E402
from shopping_agent.config import load_settings  # noqa: E402
from shopping_agent.loop import build_agent  # noqa: E402
from shopping_agent.model import RulePolicy  # noqa: E402
from shopping_agent.store import KVStore  # noqa: E402


class Recorder(RulePolicy):
    """包一层规则策略：把每一步模型收到的输入和它的输出按 OpenAI function calling 的格式记下来。"""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.log: list[dict] = []

    async def complete(self, req):
        msg = await super().complete(req)
        self.log.append({
            "step": req.step,
            "tools_visible": [t["function"]["name"] for t in req.tools],
            "system": req.system,
            "output": msg.to_message(),
        })
        return msg


def short(text: str, n: int = 160) -> str:
    text = text.replace("\n", " / ")
    return text if len(text) <= n else text[: n - 1] + "…"


def main(queries: list[str]) -> None:
    settings = load_settings()
    catalog = load_catalog(settings.catalog_path)
    model = Recorder(catalog, settings)
    agent = build_agent(catalog, settings, KVStore(), model=model)
    for q in queries:
        model.log.clear()
        out = agent.invoke({"user_id": "demo", "query": q}, {"configurable": {"thread_id": "demo"}})
        print(f"\n================ 用户：{q} ================")
        print("\n[系统提示（每一步都带，开头部分）]\n" + model.log[0]["system"][:600] + " …\n")
        for rec in model.log:
            print(f"---- 第 {rec['step']} 步 ----")
            print(f"模型这一步能看到的工具：{', '.join(rec['tools_visible'])}")
            calls = rec["output"].get("tool_calls") or []
            if calls:
                print("模型输出（tool_calls）：")
                for c in calls[:4]:
                    print("  " + json.dumps({"name": c["function"]["name"], "arguments": json.loads(c["function"]["arguments"])},
                                            ensure_ascii=False))
                if len(calls) > 4:
                    print(f"  ……同一步还有 {len(calls) - 4} 个调用（并发执行）")
                if calls[0]["function"]["name"] == "load_skill" and len(calls) > 1:
                    print("  注：规则策略知道下一步要做什么，把 load_skill 和这个 skill 的工具放在同一步（白名单按调用时刻判断）；"
                          "大模型只能调用这一步看得到的工具，所以会先 load_skill，下一步再调")
            else:
                print("模型输出（最终回复，没有工具调用，这一轮结束）：\n  " + short(rec["output"]["content"], 300))
        loads = [e for e in out["trace"] if e["type"] == "tool" and e["tool"] == "load_skill" and e["turn"] == out["turn"]]
        print(f"\n这一轮加载过的 skill：{out['skills_used']}；load_skill 调用 {len(loads)} 次")
        first = next((e for e in out["trace"] if e["type"] == "tool" and e["tool"] == "load_skill" and e["turn"] == out["turn"]), None)
        if first:
            from shopping_agent.skills import SKILLS

            name = first["args"]["name"]
            print(f"\n[load_skill({name}) 返回给模型的工具结果 = SKILL.md 正文，开头部分]\n" + SKILLS[name].instructions[:300] + " …")


if __name__ == "__main__":
    main(sys.argv[1:] or ["想买个500以内的蓝牙耳机，不要小米", "第一个和第二个对比一下"])
