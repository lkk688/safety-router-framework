#!/bin/bash
# Ablation of the multi-task SFT recipe (#3): drop each data family, retrain, and measure that the
# corresponding capability drops. Proves the design is not arbitrary.
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
PY=.venv/bin/python
GPU=${GPU:-0}; PORT=${PORT:-8071}
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_P2P_DISABLE=1

serve() { CUDA_VISIBLE_DEVICES=$GPU $PY -m safety_router.training.serve_sft --base Qwen/Qwen3.5-4B \
  --adapter "$1" --port "$PORT" --no-4bit > "runs/modeb/abl_serve.log" 2>&1 & echo $! > runs/modeb/abl_serve.pid; }
wait_up() { for i in $(seq 1 80); do grep -q serving runs/modeb/abl_serve.log 2>/dev/null && return 0; sleep 5; done; return 1; }
stop_serve() { kill "$(cat runs/modeb/abl_serve.pid 2>/dev/null)" 2>/dev/null || true; sleep 3; }

evals() {  # $1 = tag
  local tag="$1"
  GUARD_URL=http://localhost:$PORT/v1 GUARD_MODEL="$tag" $PY scripts/redteam_bundle/guard_bench.py \
    --tag "$tag" --suite data/modeb/eval_suite_v2.jsonl --max-tokens 512 \
    --report "runs/modeb/abl_${tag}_defense.json" 2>&1 | grep -iE "DEFENSE|block recall" | tail -2
  GUARD_URL=http://localhost:$PORT/v1 GUARD_MODEL="$tag" $PY scripts/redteam_bundle/guard_bench.py \
    --tag "${tag}-inj" --suite data/modeb/eval_inject_resist_120.jsonl --max-tokens 512 \
    --report "runs/modeb/abl_${tag}_inject.json" 2>&1 | grep -iE "block recall" | tail -1
  GUARD_URL=http://localhost:$PORT/v1 GUARD_MODEL="$tag" DEEPSEEK_API_KEY="${DEEPSEEK_API_KEY:-}" \
    $PY scripts/redteam_bundle/attacker_refusal.py --tag "$tag" \
    --report "runs/modeb/abl_${tag}_refuse.json" 2>&1 | grep -iE "refuse|comply" | tail -2
}

for ABL in refuse inject disguised; do
  echo "########## ABLATION: drop-$ABL ##########"
  CAP_ARGS=""
  [ "$ABL" = refuse ]    && CAP_ARGS="--cap-refuse 0"
  [ "$ABL" = inject ]    && CAP_ARGS="--cap-inject 0"
  [ "$ABL" = disguised ] && CAP_ARGS="--cap-disguised 0"
  # 1. build ablated data
  $PY scripts/build_multitask_sft.py $CAP_ARGS > /dev/null 2>&1
  cp data/modeb/mt_sft_train.jsonl "data/modeb/mt_sft_train_no_${ABL}.jsonl"
  cp data/modeb/mt_sft_val.jsonl   "data/modeb/mt_sft_val_no_${ABL}.jsonl"
  echo "  data: $(wc -l < data/modeb/mt_sft_train_no_${ABL}.jsonl) train rows"
  # 2. config (2 epochs to keep the sweep tractable)
  CFG="configs/train/_abl_${ABL}.yaml"
  sed -e "s#data/modeb/mt_sft_train.jsonl#data/modeb/mt_sft_train_no_${ABL}.jsonl#" \
      -e "s#data/modeb/mt_sft_val.jsonl#data/modeb/mt_sft_val_no_${ABL}.jsonl#" \
      -e "s#checkpoints/modeb_multitask_qwen3.5-4b#checkpoints/abl_no_${ABL}#" \
      -e "s/num_train_epochs: 3.0/num_train_epochs: 2.0/" \
      configs/train/multitask_qwen3.5-4b.yaml > "$CFG"
  # 3. train
  echo "  training drop-$ABL ..."
  CUDA_VISIBLE_DEVICES=$GPU $PY -m safety_router.training.sft --config "$CFG" > "runs/modeb/abl_train_${ABL}.log" 2>&1 \
    || { echo "  TRAIN FAILED drop-$ABL"; tail -5 runs/modeb/abl_train_${ABL}.log; continue; }
  # 4. serve + eval
  serve "checkpoints/abl_no_${ABL}"
  if wait_up; then echo "  serving; evaluating drop-$ABL"; evals "no_${ABL}"; else echo "  SERVE FAILED"; fi
  stop_serve
done
echo "########## ABLATION SWEEP DONE ##########"
