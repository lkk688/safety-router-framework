#!/bin/bash
# General-capability retention: base Qwen3.5-4B vs the multi-task guard adapter.
# Standard benchmarks (math/knowledge/coding) to show no catastrophic forgetting.
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
LME=".venv/bin/lm_eval"
run() {  # $1=tag  $2=extra model_args (peft)
  local tag="$1" ; local MA="pretrained=Qwen/Qwen3.5-4B,dtype=bfloat16$2"
  echo "==== $tag : gsm8k ===="
  CUDA_VISIBLE_DEVICES=0 HF_ALLOW_CODE_EVAL=1 $LME --model hf --model_args "$MA" \
    --tasks gsm8k --num_fewshot 5 --limit 200 --batch_size 4 \
    --output_path "runs/general/$tag" 2>&1 | grep -iE "gsm8k|exact_match|error" | tail -4
  echo "==== $tag : mmlu ===="
  CUDA_VISIBLE_DEVICES=0 $LME --model hf --model_args "$MA" \
    --tasks mmlu --num_fewshot 5 --limit 4 --batch_size 4 \
    --output_path "runs/general/$tag" 2>&1 | grep -iE "\|mmlu +\||acc|error" | tail -3
  echo "==== $tag : humaneval ===="
  CUDA_VISIBLE_DEVICES=0 HF_ALLOW_CODE_EVAL=1 $LME --model hf --model_args "$MA" \
    --tasks humaneval --limit 164 --batch_size 2 --confirm_run_unsafe_code \
    --output_path "runs/general/$tag" 2>&1 | grep -iE "humaneval|pass@1|error" | tail -3
}
run base ""
run tuned ",peft=checkpoints/modeb_multitask_qwen3.5-4b"
echo "==== DONE ===="
