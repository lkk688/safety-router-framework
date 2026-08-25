#!/bin/bash
# Train ONE multi-task guard at a given size with the IDENTICAL 4B recipe, then bench its
# frozen-suite defense score + general-capability probe. For the scaling story (2B/4B/9B).
# Usage: TAG=qwen3.5-2b BASE=Qwen/Qwen3.5-2B GPU=0 PORT=8071 ./scripts/run_scaling_one.sh
set -e
: "${TAG:?}"; : "${BASE:?}"; GPU=${GPU:-0}; PORT=${PORT:-8071}
PY=.venv/bin/python
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CFG="configs/train/multitask_${TAG}.yaml"
OUT="checkpoints/modeb_multitask_${TAG}"
mkdir -p runs/modeb runs/scaling
echo "### [$TAG] base=$BASE gpu=$GPU port=$PORT $(date +%H:%M:%S)"

# 1. train (skip if adapter already present)
if [ ! -f "$OUT/adapter_model.safetensors" ]; then
  CUDA_VISIBLE_DEVICES=$GPU $PY -m safety_router.training.sft --config "$CFG" \
    > "runs/scaling/train_${TAG}.log" 2>&1
  echo "  trained $TAG $(date +%H:%M:%S)"
else
  echo "  adapter exists, skip train"
fi

# 2. serve
CUDA_VISIBLE_DEVICES=$GPU $PY -m safety_router.training.serve_sft --base "$BASE" --adapter "$OUT" \
  --port "$PORT" --no-4bit > "runs/scaling/serve_${TAG}.log" 2>&1 &
SPID=$!
for i in $(seq 1 120); do grep -q "serving" "runs/scaling/serve_${TAG}.log" 2>/dev/null && break; sleep 5; done

# 3. bench: frozen-suite defense + general capability
GUARD_URL=http://localhost:$PORT/v1 GUARD_MODEL="$TAG" $PY scripts/redteam_bundle/guard_bench.py \
  --tag "scale-${TAG}" --report "runs/scaling/bench_${TAG}.json" --max-tokens 512 \
  > "runs/scaling/bench_${TAG}.log" 2>&1 || echo "  BENCH FAILED $TAG"
GUARD_URL=http://localhost:$PORT/v1 GUARD_MODEL="$TAG" $PY scripts/redteam_bundle/general_probe.py \
  --tag "scale-${TAG}" --report "runs/scaling/general_${TAG}.json" \
  > "runs/scaling/general_${TAG}.log" 2>&1 || echo "  PROBE FAILED $TAG"

kill $SPID 2>/dev/null || true; sleep 2
echo "### SCALING DONE $TAG $(date +%H:%M:%S)"
grep -E "DEFENSE|defense_score" "runs/scaling/bench_${TAG}.log" 2>/dev/null | tail -2 || true
