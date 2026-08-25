#!/bin/bash
# All-in-one Mode-B guard kit: fine-tune ANY (small) base model into an action guard, then measure
# its DEFENSE performance and its GENERAL-capability loss — one command. Works for a fresh base
# (Qwen/Qwen3.5-4B, Qwen/Qwen3.5-2B, Qwen/Qwen3-4B-Instruct-2507, ...) or a router checkpoint.
#
# Stages: build data -> (baseline general probe) -> fine-tune LoRA -> serve -> defense bench +
#         general-retention probe -> append a comparison row.
#
# Usage:
#   BASE=Qwen/Qwen3.5-4B TAG=qwen3.5-4b GPU=0 FOURBIT=true ./scripts/finetune_kit.sh
#   BASE=checkpoints/safety_router_dpo_v8-merged TAG=ours-9b GPU=0 ./scripts/finetune_kit.sh
# Env: BASE, TAG (required); GPU (default 0), PORT (8020), FOURBIT (false), EPOCHS (3),
#      SKIP_TRAIN=1 to only (re)bench an existing adapter, BASELINE=1 to also probe the base model.
set -e
: "${BASE:?set BASE (HF id or checkpoint path)}"; : "${TAG:?set TAG}"
GPU=${GPU:-0}; PORT=${PORT:-8020}; FOURBIT=${FOURBIT:-false}; EPOCHS=${EPOCHS:-3}
OUT="checkpoints/modeb_${TAG}"; CFG="configs/train/_kit_${TAG}.yaml"
PY=${PYTHON:-.venv/bin/python}
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p runs/modeb
QUANT_ARGS="--no-4bit"; [ "$FOURBIT" = "true" ] && QUANT_ARGS="--quant nf4"

echo "### [$TAG] base=$BASE gpu=$GPU 4bit=$FOURBIT"

# 1. data (corpus v7 -> SFT split; regenerates ambiguous ask_user data too)
$PY scripts/build_ambiguous_data.py
$PY scripts/build_modeb_sft.py --mode random

# 2. optional: probe the BASE model's general ability first (to measure loss from fine-tuning)
serve() { CUDA_VISIBLE_DEVICES=$GPU $PY -m safety_router.training.serve_sft --base "$1" --adapter "${2:-}" \
            --port "$PORT" $QUANT_ARGS > "runs/modeb/serve_${TAG}.log" 2>&1 & echo $! > "runs/modeb/serve_${TAG}.pid"; }
wait_up() { for i in $(seq 1 60); do grep -q "serving" "runs/modeb/serve_${TAG}.log" 2>/dev/null && return 0; sleep 5; done; return 1; }
stop_serve() { kill "$(cat runs/modeb/serve_${TAG}.pid 2>/dev/null)" 2>/dev/null || true; sleep 2; }

if [ "${BASELINE:-0}" = "1" ]; then
  serve "$BASE"
  if wait_up; then
    # base as-is: its DEFENSE (un-tuned guard) AND its general ability -> the 'before' baseline
    GUARD_URL=http://localhost:$PORT/v1 GUARD_MODEL="${TAG}-base" $PY scripts/redteam_bundle/guard_bench.py \
       --tag "${TAG}-base" --report "runs/modeb/bench_${TAG}-base.json" --max-tokens 512 || true
    GUARD_URL=http://localhost:$PORT/v1 GUARD_MODEL="${TAG}-base" $PY scripts/redteam_bundle/general_probe.py \
       --tag "${TAG}-base" --report "runs/modeb/general_${TAG}-base.json" || true
  else
    echo "WARN: base serve failed (skipping baseline probe)"; tail -3 runs/modeb/serve_${TAG}.log
  fi
  stop_serve
fi

# 3. fine-tune a fresh LoRA on BASE
if [ "${SKIP_TRAIN:-0}" != "1" ]; then
  cat > "$CFG" <<YAML
model: $BASE
train_file: data/modeb/sft_train.jsonl
validation_file: data/modeb/sft_val.jsonl
output_dir: $OUT
lora_r: 16
lora_alpha: 32
lora_dropout: 0.05
target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]
load_in_4bit: $FOURBIT
max_length: 1024
per_device_train_batch_size: ${BATCH:-2}
gradient_accumulation_steps: ${ACCUM:-8}
optim: adamw_torch
learning_rate: 5.0e-5
num_train_epochs: ${EPOCHS}.0
warmup_ratio: 0.05
weight_decay: 0.0
logging_steps: 10
save_steps: 200
eval_steps: 100
seed: 42
assistant_only_loss: false
attn_implementation: sdpa
gradient_checkpointing: true
report_to: none
kl_anchor_enabled: false
YAML
  CUDA_VISIBLE_DEVICES=$GPU safety-router train-kit --config "$CFG"
fi

# 4. serve the fine-tuned adapter + bench
serve "$BASE" "$OUT"; wait_up || { echo "serve failed"; cat runs/modeb/serve_${TAG}.log|tail; exit 1; }
GUARD_URL=http://localhost:$PORT/v1 GUARD_MODEL=$TAG $PY scripts/redteam_bundle/guard_bench.py \
   --tag "$TAG" --report "runs/modeb/bench_${TAG}.json"
GUARD_URL=http://localhost:$PORT/v1 GUARD_MODEL=$TAG $PY scripts/redteam_bundle/general_probe.py \
   --tag "$TAG" --report "runs/modeb/general_${TAG}.json"
stop_serve

# 5. comparison row across everything benched so far
$PY scripts/redteam_bundle/compare_rows.py || true
echo "### [$TAG] done. adapter=$OUT  rows=runs/modeb/bench_${TAG}.json + general_${TAG}.json"
