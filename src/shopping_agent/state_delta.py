"""Shopping State 的增量合并（Delta Merge）。

每轮不让解析器重新输出一份完整约束，而是输出“这句话改了什么”（一个 StateDelta），
再由 apply_delta() 按固定规则合并进已有状态。所有对约束的修改都走这一个函数：

| 来源 source | 例子 | 是否算用户原话（进长期记忆） |
| --- | --- | --- |
| user | “500 以内，不要小米” | 是 |
| profile | 新会话沿用画像：不看小米 | 否 |
| relative | “有没有更便宜的” -> 预算上限收紧到锚点价 - 1 | 否 |

为什么要 delta 而不是全量覆盖：
- 全量覆盖依赖模型每轮把旧约束原样抄回来，漏抄一个字段就等于把约束删了；
- delta 只描述变化，合并规则写在代码里，确定、可测试；
- trace 里能直接看到“这一轮到底改了什么”，长期记忆也只从用户的 delta 里抽事实。

合并规则（字段语义）：

| 字段 | 类型 | 规则 |
| --- | --- | --- |
| category | 标量 | set 覆盖；和旧品类不同时先 reset（旧预算、品牌、属性对新品类没有意义） |
| budget_min / budget_max | 标量 | set 覆盖 |
| brands_exclude | 集合 | add 取并集（说过不要的，后面一直不要） |
| brands_include | 列表 | set 覆盖 |
| features | 集合 | add 取并集 |
| specs | 字典（规格名 -> 范围） | set 按规格名覆盖（只改说到的那一项）；unset 传规格名列表删掉 |

冲突处理（以新为准，并把冲突写进 trace、告诉用户）：
- 同一个品牌既在 include 又在 exclude：这一轮说的赢。“只看索尼” -> 从 exclude 移除；
  之前“只看索尼”、这轮“不要索尼” -> 从 include 移除；
- budget_min > budget_max：这一轮设的那个边界赢，另一个清掉。
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from .understanding import TurnParse

Op = Literal["set", "unset", "add", "remove", "reset"]
Source = Literal["user", "profile", "relative"]

SCALARS = ("category", "budget_min", "budget_max")
SET_FIELDS = ("brands_exclude", "features")  # 集合语义，排序存储
LIST_FIELDS = ("brands_include",)
DICT_FIELDS = ("specs",)  # 数值规格硬约束：{"重量": {"max": 250, "unit": "g"}}
FIELDS = SCALARS + SET_FIELDS + LIST_FIELDS + DICT_FIELDS


class DeltaOp(BaseModel):
    op: Op
    field: str = "*"
    value: Any = None
    reason: str = ""

    def short(self) -> str:
        v = "" if self.value is None else f"={self.value}"
        return f"{self.op}:{self.field}{v}"


class StateDelta(BaseModel):
    source: Source = "user"
    ops: list[DeltaOp] = Field(default_factory=list)

    def touched(self) -> set[str]:
        return {o.field for o in self.ops}


class MergeResult(BaseModel):
    constraints: dict[str, Any]
    conflicts: list[str] = Field(default_factory=list)  # 给 trace 和用户看的冲突说明


def empty_constraints() -> dict[str, Any]:
    return {"brands_exclude": [], "brands_include": [], "features": []}


def delta_from_parse(prev: dict[str, Any], p: TurnParse) -> StateDelta:
    """把单轮解析结果翻译成 delta。解析器只管“这句话说了什么”，合并规则在 apply_delta。"""
    ops: list[DeltaOp] = []
    if p.category and prev.get("category") and p.category != prev["category"]:
        ops.append(DeltaOp(op="reset", reason=f"切换品类 {prev['category']} -> {p.category}"))
    if p.category:
        ops.append(DeltaOp(op="set", field="category", value=p.category))
    if p.budget_min is not None:
        ops.append(DeltaOp(op="set", field="budget_min", value=p.budget_min))
    if p.budget_max is not None:
        ops.append(DeltaOp(op="set", field="budget_max", value=p.budget_max))
    if p.brands_exclude:
        ops.append(DeltaOp(op="add", field="brands_exclude", value=sorted(p.brands_exclude)))
    if p.brands_include:
        ops.append(DeltaOp(op="set", field="brands_include", value=list(p.brands_include)))
    if p.features:
        ops.append(DeltaOp(op="add", field="features", value=sorted(p.features)))
    if p.specs:
        ops.append(DeltaOp(op="set", field="specs", value=p.specs))
    return StateDelta(source="user", ops=ops)


def apply_delta(prev: dict[str, Any], delta: StateDelta) -> MergeResult:
    """纯函数：不修改 prev，返回合并后的新约束和冲突说明。"""
    c: dict[str, Any] = {**empty_constraints(), **{k: (list(v) if isinstance(v, list) else v) for k, v in prev.items()}}
    conflicts: list[str] = []

    for o in delta.ops:
        if o.op == "reset":
            c = empty_constraints()
            continue
        if o.field not in FIELDS:
            raise ValueError(f"unknown field: {o.field}")
        if o.field in DICT_FIELDS:
            cur = dict(c.get(o.field) or {})
            if o.op == "set":
                cur.update({k: dict(v) for k, v in (o.value or {}).items()})
            elif o.op in ("unset", "remove"):
                names = o.value if isinstance(o.value, list) else ([o.value] if o.value else list(cur))
                for k in names:
                    cur.pop(k, None)
            if cur:
                c[o.field] = cur
            else:
                c.pop(o.field, None)
            continue
        if o.op == "set":
            c[o.field] = list(o.value) if isinstance(o.value, list) else o.value
        elif o.op == "unset":
            if o.field in SCALARS:
                c.pop(o.field, None)
            else:
                c[o.field] = []
        elif o.op == "add":
            vals = o.value if isinstance(o.value, list) else [o.value]
            c[o.field] = sorted(set(c.get(o.field, [])) | set(vals))
        elif o.op == "remove":
            vals = o.value if isinstance(o.value, list) else [o.value]
            c[o.field] = [v for v in c.get(o.field, []) if v not in set(vals)]

    touched = delta.touched()

    # 品牌冲突：这一轮动了哪边，哪边赢
    both = set(c["brands_include"]) & set(c["brands_exclude"])
    if both:
        names = "、".join(sorted(both))
        if "brands_exclude" in touched and "brands_include" not in touched:
            c["brands_include"] = [b for b in c["brands_include"] if b not in both]
            conflicts.append(f"之前指定了{names}，这次说不要，以这次为准")
        else:
            # 这一轮指定了品牌（“只看索尼”），顺带把它从排除里移除。属于正常合并，不提示
            c["brands_exclude"] = sorted(set(c["brands_exclude"]) - both)

    # 预算区间冲突：这一轮设的边界赢
    lo, hi = c.get("budget_min"), c.get("budget_max")
    if lo is not None and hi is not None and lo > hi:
        if "budget_max" in touched and "budget_min" not in touched:
            c.pop("budget_min")
            conflicts.append(f"新的预算上限 {hi} 元低于之前的下限 {lo} 元，已去掉下限")
        elif "budget_min" in touched and "budget_max" not in touched:
            c.pop("budget_max")
            conflicts.append(f"新的预算下限 {lo} 元高于之前的上限 {hi} 元，已去掉上限")
        else:  # 同一句话里给反了（“1000 到 500”），解析器一般已经排好序，这里兜底
            c["budget_min"], c["budget_max"] = hi, lo

    for f in SET_FIELDS:
        c[f] = sorted(set(c.get(f, [])))
    return MergeResult(constraints=c, conflicts=conflicts)
