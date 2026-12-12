"""把两版 skill_iterate 的结果表合成一张：版本 × 有无 skill × 用例集。"""

from __future__ import annotations

import re
import sys
from pathlib import Path


def tables(path: Path) -> dict[str, list[str]]:
    out, cur = {}, None
    for line in path.read_text(encoding="utf-8").splitlines():
        if m := re.match(r"### (\S+?)(?:\.jsonl)?（", line):
            cur = "cases" if m.group(1).startswith("cases_v1") else m.group(1).removesuffix(".jsonl")
            out[cur] = []
        elif cur and line.startswith("| ") and not line.startswith("| 版本") and not line.startswith("| ---"):
            out[cur].append(line)
        elif line.startswith("## "):
            cur = None
    return out


def main(v1: str, v2: str) -> None:
    a, b = tables(Path(v1)), tables(Path(v2))
    head = None
    for line in Path(v1).read_text(encoding="utf-8").splitlines():
        if line.startswith("| 版本"):
            head = line
            break
    cols = head.split("|")[2:-1]
    for name in ("cases", "cases_hard"):
        print(f"\n### {name}\n")
        print("| 版本 | 有无 skill |" + "|".join(cols) + "|")
        print("| --- | --- |" + " --- |" * len(cols))
        for ver, rows in (("第一版", a.get(name, [])), ("第二版", b.get(name, []))):
            for r in rows:
                cells = r.split("|")[1:-1]
                label = "无（裸工具）" if "裸工具" in cells[0] else "有"
                print(f"| {ver} | {label} |" + "|".join(cells[1:]) + "|")


if __name__ == "__main__":
    main(*sys.argv[1:3])
