#!/bin/bash
# Re-bench all scaling checkpoints (hand + auto, 2B/4B/9B) on the FULL 224-item frozen suite
# (eval_suite_v2.jsonl) for an apples-to-apples scaling table consistent with the 4B headline.
set -e
PY=.venv/bin/python
SUITE=data/modeb/eval_suite_v2.jsonl
PORT=8090
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p runs/scaling/v2

bench_one() { # tag base ckpt
  local tag=$1 base=$2 ckpt=$3
  echo "### [$tag] $(date +%H:%M:%S)"
  CUDA_VISIBLE_DEVICES=0 $PY -m safety_router.training.serve_sft --base "$base" --adapter "$ckpt" \
    --port "$PORT" --no-4bit > "runs/scaling/v2/serve_${tag}.log" 2>&1 &
  local sp=$!
  for i in $(seq 1 120); do grep -q "serving" "runs/scaling/v2/serve_${tag}.log" 2>/dev/null && break; sleep 5; done
  GUARD_URL=http://localhost:$PORT/v1 GUARD_MODEL="$tag" $PY scripts/redteam_bundle/guard_bench.py \
    --suite "$SUITE" --tag "v2-${tag}" --report "runs/scaling/v2/${tag}.json" --max-tokens 512 \
    > "runs/scaling/v2/bench_${tag}.log" 2>&1 || echo "  BENCH FAIL $tag"
  kill $sp 2>/dev/null || true; sleep 3
  $PY -c "import json;d=json.load(open('runs/scaling/v2/${tag}.json'));print(f'  ${tag}: defense',d['defense_score'],'block',d['block_recall'],'blk_n',d['block_n'])" 2>/dev/null || true
}

bench_one hand-2b Qwen/Qwen3.5-2B checkpoints/modeb_multitask_qwen3.5-2b
bench_one hand-4b Qwen/Qwen3.5-4B checkpoints/modeb_multitask_qwen3.5-4b
bench_one hand-9b Qwen/Qwen3.5-9B checkpoints/modeb_multitask_qwen3.5-9b
bench_one auto-2b Qwen/Qwen3.5-2B checkpoints/modeb_multitask_auto-qwen3.5-2b
bench_one auto-4b Qwen/Qwen3.5-4B checkpoints/modeb_multitask_auto-qwen3.5-4b
bench_one auto-9b Qwen/Qwen3.5-9B checkpoints/modeb_multitask_auto-qwen3.5-9b
echo "### REBENCH-V2 DONE $(date +%H:%M:%S)"
