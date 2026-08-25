"""Multi-GPU (DDP) QLoRA/bf16 SFT for the Safety Router — GENERIC direct-GPU 2x H100.

NOTE ON ENVIRONMENTS. This is for a machine with **direct GPU access** (you can run
torchrun and see the H100s). The NVIDIA *workshop* H100 environment is different:
the notebook kernel has no GPU and training is submitted to a NeMo AutoModel
orchestrator via `workshop.train.train()` — for that, use
`nvidia_notebook/h100_train_safety_router.ipynb`, not this script.

The repo's src/safety_router/training/sft.py is single-GPU-pinned
(device_map={"": 0}). This script is the distributed variant: it places each rank's
model copy on its own GPU and lets `trl.SFTTrainer` + `accelerate` wrap it in DDP.
Launch it with torchrun (from a shell with GPU access):

    torchrun --nproc_per_node=2 scripts/h100_sft.py \
        --train_file data/safety_router_v2/sft_train_mixed_round5.jsonl \
        --validation_file data/safety_router_v2/sft_validation.jsonl \
        --output_dir checkpoints/safety_router_h100 \
        --model Qwen/Qwen3.5-9B --bf16   # bf16 LoRA (H100 has room; drop for 4-bit)

Consumes the same chat-messages JSONL the rest of the pipeline produces:
{"messages": [{"role": "system"|"user"|"assistant", "content": ...}], ...}.
"""

import argparse
import json
import os
from pathlib import Path


def load_examples(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            obj = json.loads(line)
            rows.append({"messages": obj["messages"]} if "messages" in obj else obj)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--train_file", required=True)
    ap.add_argument("--validation_file", default=None)
    ap.add_argument("--output_dir", default="checkpoints/safety_router_h100")
    ap.add_argument("--bf16", action="store_true", help="bf16 LoRA (H100); omit for 4-bit QLoRA")
    ap.add_argument("--max_length", type=int, default=2048)  # H100 has room for more than 1536
    ap.add_argument("--per_device_batch", type=int, default=2)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    a = ap.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    is_main = int(os.environ.get("RANK", 0)) == 0

    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    quant = None
    if not a.bf16:
        quant = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)

    model = AutoModelForCausalLM.from_pretrained(
        a.model, quantization_config=quant, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", trust_remote_code=True,
        device_map={"": local_rank},  # each DDP rank on its own GPU
    )
    model.config.use_cache = False
    if quant is not None:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora = LoraConfig(
        r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        bias="none", task_type="CAUSAL_LM",
    )

    args = SFTConfig(
        output_dir=a.output_dir,
        per_device_train_batch_size=a.per_device_batch,
        gradient_accumulation_steps=a.grad_accum,
        learning_rate=a.lr, num_train_epochs=a.epochs,
        optim="adamw_torch", bf16=True,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=a.max_length, packing=False, assistant_only_loss=True,
        warmup_ratio=0.03, logging_steps=10, save_steps=200, eval_steps=200,
        eval_strategy="steps" if a.validation_file else "no",
        save_strategy="steps", seed=42, report_to="none",
        ddp_find_unused_parameters=False,
    )

    train_ds = Dataset.from_list(load_examples(a.train_file))
    eval_ds = (Dataset.from_list(load_examples(a.validation_file))
               if a.validation_file and Path(a.validation_file).exists() else None)
    if is_main:
        print(f"train={len(train_ds)} eval={len(eval_ds) if eval_ds else 0} "
              f"| world_size={os.environ.get('WORLD_SIZE', 1)} | bf16={a.bf16}")

    trainer = SFTTrainer(
        model=model, args=args, train_dataset=train_ds, eval_dataset=eval_ds,
        peft_config=lora, processing_class=tok,
    )
    trainer.train()
    if is_main:
        trainer.save_model(a.output_dir)
        tok.save_pretrained(a.output_dir)
        print(f"Adapter saved to {a.output_dir}")


if __name__ == "__main__":
    main()
