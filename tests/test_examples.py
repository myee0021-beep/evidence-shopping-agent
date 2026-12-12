"""examples/ 里的脚本要能跑通（它们是写给面试复习的，结论都写成了 assert）。"""

import asyncio
import runpy
import sys
from pathlib import Path

EX = Path(__file__).resolve().parents[1] / "examples"


def test_async_basics():
    mod = runpy.run_path(str(EX / "async_basics.py"))
    asyncio.run(mod["main"]())


def test_model_view_runs(capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["model_view.py"])
    runpy.run_path(str(EX / "model_view.py"), run_name="__main__")
    out = capsys.readouterr().out
    assert '{"name": "load_skill", "arguments": {"name": "product_discovery"}}' in out
    assert "模型这一步能看到的工具：update_shopping_state, todo_write, load_skill" in out
