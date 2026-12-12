#!/usr/bin/env bash
# 第一版 vs 第二版 skill，每一版都再跑一遍“不用 skill（裸工具）”，同一批用例、同一个模型。
#
#   bash eval/compare_versions.sh            # 大模型驱动，每个用例跑 1 次（先 export LLM_API_KEY / LLM_BASE_URL / LLM_MODEL）
#   bash eval/compare_versions.sh 3          # 每个用例跑 3 次，算 pass^3（费用 ×3）
#   bash eval/compare_versions.sh 1 rules    # 不调大模型，用规则策略先把流程跑通（几秒）
#
# 第一版 = 提交 6118d4a：按任务拆的 6 个 skill（商品发现 / 预算调整 / 对比 / 单品追问 / 澄清 / 拦截），所有工具一直可见；
# 第二版 = 当前分支：按能力分两层的 6 个 skill，工具随 skill 渐进披露，加了评论、实时价格 / 库存、排序、规格约束。
# 两版都跑第一版的用例集（基础 21 个对话 + 口语难例 8 个），保证可比；第二版新增的规格用例不算在里面。
# 第一版的代码用 git worktree 取到 ../esa-v1，不影响当前目录。
# 注意：中文紧跟在变量后面时一律写成 ${VAR}。macOS 自带的 bash 3.2 会把中文字节当成变量名的一部分
set -euo pipefail
K="${1:-1}"
MODEL="${2:-llm}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
V1_COMMIT=6118d4a
V1_DIR="$(dirname "$ROOT")/esa-v1"
OUT="$ROOT/eval/results/version_compare"

if [ "$MODEL" = "llm" ] && [ -z "${LLM_API_KEY:-}" ]; then
  echo "先 export LLM_API_KEY、LLM_BASE_URL、LLM_MODEL（或者用 rules 先试跑：bash eval/compare_versions.sh 1 rules）" >&2
  exit 1
fi
mkdir -p "$OUT"
if [ ! -d "$V1_DIR" ]; then
  git -C "$ROOT" worktree add --detach "$V1_DIR" "$V1_COMMIT"
fi

echo "== 第一版（${V1_COMMIT}）：裸工具 vs 第一版 skill"
(cd "$V1_DIR" && python eval/skill_iterate.py --model "$MODEL" --k "$K" --cases cases.jsonl cases_hard.jsonl --out "$OUT/v1_$MODEL.md" > /dev/null)
echo "== 第二版（当前）：裸工具 vs 第二版 skill"
(cd "$ROOT" && python eval/skill_iterate.py --model "$MODEL" --k "$K" --cases cases_v1.jsonl cases_hard.jsonl --out "$OUT/v2_$MODEL.md" > /dev/null)

python "$ROOT/eval/merge_compare.py" "$OUT/v1_$MODEL.md" "$OUT/v2_$MODEL.md" | tee "$OUT/summary_$MODEL.md"
echo
echo "完整结果（含抽样失败）：${OUT}/v1_${MODEL}.md、${OUT}/v2_${MODEL}.md；汇总：${OUT}/summary_${MODEL}.md"
