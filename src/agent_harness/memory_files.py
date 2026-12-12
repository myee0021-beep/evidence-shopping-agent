"""四层文件记忆：全局 / 项目 / 用户 / 会话。以 Markdown 文件落盘，通过上下文钩子按层注入系统提示。

参考 Claude Code 的记忆文件分层（用户级、项目级）和 learn-claude-code 把会话转录、摘要落成文件的做法：

| 层 | 文件 | 谁写 | 放什么 |
| --- | --- | --- | --- |
| 全局 global | global/MEMORY.md | 人（随代码发布） | 跨领域、跨用户的规则：身份、语气、隐私底线 |
| 项目 project | project/<领域>.md | 人（随代码发布） | 这个领域的业务知识和 SOP 要点，比如购物的品类、价格口径 |
| 用户 user | user/<user_id>.md | Agent（每轮结束） | 这个用户的长期画像，比如不喜欢的品牌、常用预算 |
| 会话 session | session/<thread_id>.md | Agent（每轮结束） | 这次对话的摘要（上下文压缩产生的） |

全局、项目两层是只读的（static_dir），用户、会话两层写在 runtime_dir；runtime_dir 不设就只存内存。
加载顺序从宽到窄：全局 -> 项目 -> 用户 -> 会话，越往后越具体。每层有字数上限，防止记忆把上下文撑爆。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

LAYERS = ("global", "project", "user", "session")
TITLES = {"global": "全局", "project": "项目", "user": "用户", "session": "本次会话"}


class MemoryFiles:
    def __init__(self, static_dir: str | Path | None, runtime_dir: str | Path | None = None, project: str = "default",
                 max_chars: int = 600):
        self.static_dir = Path(static_dir) if static_dir else None
        self.runtime_dir = Path(runtime_dir) if runtime_dir else None
        self.project, self.max_chars = project, max_chars
        self._mem: dict[str, str] = {}

    def _path(self, layer: str, key: str) -> str:
        return {"global": "global/MEMORY.md", "project": f"project/{self.project}.md",
                "user": f"user/{key}.md", "session": f"session/{key}.md"}[layer]

    def read(self, layer: str, key: str = "") -> str:
        rel = self._path(layer, key)
        if rel in self._mem:
            return self._mem[rel]
        for base in (self.runtime_dir, self.static_dir):
            if base is not None and (base / rel).exists():
                return (base / rel).read_text(encoding="utf-8")
        return ""

    def write(self, layer: str, key: str, text: str) -> None:
        if layer in ("global", "project"):
            raise PermissionError("global / project memory is maintained by people, not written at runtime")
        rel = self._path(layer, key)
        if self.runtime_dir is None:
            self._mem[rel] = text
            return
        path = self.runtime_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def context(self, state: dict[str, Any]) -> str | None:
        """上下文钩子：按层拼成系统提示里的“记忆”一节。"""
        keys = {"global": "", "project": "", "user": state.get("user_id", ""), "session": state.get("thread_id", "")}
        parts = []
        for layer in LAYERS:
            text = self.read(layer, keys[layer]).strip()
            if text:
                if len(text) > self.max_chars:
                    text = text[: self.max_chars] + "……"
                parts.append(f"### {TITLES[layer]}\n{text}")
        return "## 记忆\n" + "\n\n".join(parts) if parts else None
