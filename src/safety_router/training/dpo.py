"""QLoRA DPO for the Safety Router — continuous improvement on on-policy data.

Round 7. SFT (rounds 1-6) only ever showed the model the *correct* answer, so it
never learned from its own mistakes. This stage takes the on-policy preference set
built by `safety_router.train.preference` (each row is `{prompt, chosen, rejected}`
where *rejected* is the round-6 router's own error — a missed injection, a wrong
span/policy, or malformed JSON) and runs Direct Preference Optimization on top of the
round-6 adapter.

Memory recipe (fits a single 16 GB RTX 5080, same envelope as SFT):
  * base loaded in 4-bit nf4;
  * the round-6 LoRA adapter is loaded as the *trainable policy* (is_trainable=True);
  * ref_model=None -> TRL computes the reference log-probs by DISABLING the adapter,
    so the reference is the (frozen) 4-bit base — no second model in memory.
  DPO does 4 forwards (policy+ref, over chosen+rejected); grad checkpointing + batch 1
  keeps it inside 16 GB at seq <= 2304.

Only stdlib at import; torch/transformers/trl/peft are imported inside functions.

Usage (in the training conda env, one GPU selected):
    python -m safety_router.training.dpo --config configs/train/qwen3_5_9b_dpo_round7.yaml --check
    python -m safety_router.training.dpo --config configs/train/qwen3_5_9b_dpo_round7.yaml
    python -m safety_router.training.dpo --config configs/train/qwen3_5_9b_dpo_round7.yaml --merge
"""

import argparse
import inspect
import json
from dataclasses import dataclass, field
from pathlib import Path

from safety_router.training.sft import _supported_kwargs  # version-drift-safe kwarg filter


@dataclass
class DPOSettings:
    model: str = "Qwen/Qwen3.5-9B"
    # The SFT adapter DPO starts from AND regularizes against (round-6).
    sft_adapter: str = "checkpoints/safety_router_sft_v6"
    train_file: str = "data/safety_router_v2/dpo_pairs_full.jsonl"
    output_dir: str = "checkpoints/safety_router_dpo_v7"
    # 4-bit QLoRA (same as SFT)
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    # Reference model for the DPO KL term:
    #   merge_sft_reference=True  -> merge round-6 into the base and train a FRESH
    #     DPO adapter on top; the adapter-disabled reference is then round-6 itself,
    #     so KL=0 at init and DPO cannot erode round-6's detection (needs a bf16
    #     base in memory, so a big card — the 96 GB RTX PRO 6000).
    #   merge_sft_reference=False -> load the round-6 adapter as the trainable policy;
    #     the adapter-disabled reference is the raw base (the standard QLoRA-DPO
    #     recipe that fits 16 GB, at the cost of some pull back toward the base).
    merge_sft_reference: bool = False
    # LoRA config for the fresh DPO adapter (merge_sft_reference path)
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
        ]
    )
    # DPO
    beta: float = 0.1  # KL strength to the reference; higher = stay closer to round-6
    loss_type: str = "sigmoid"  # vanilla DPO
    # The full-vocab (~152k) fp32 logit upcast over chosen+rejected is the memory
    # ceiling on 16 GB, so seq is capped tighter than SFT and ref log-probs are
    # precomputed (policy-only training loop = 2 forwards, not 4).
    max_length: int = 1536  # prompt + completion; longer pairs are truncated
    max_prompt_length: int = 1024
    precompute_ref_log_probs: bool = True
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    optim: str = "paged_adamw_8bit"
    learning_rate: float = 5.0e-6  # DPO wants a much smaller LR than SFT's 2e-4
    num_train_epochs: float = 2.0
    max_steps: int = -1
    warmup_ratio: float = 0.1
    weight_decay: float = 0.0
    lr_scheduler_type: str = "cosine"
    logging_steps: int = 10
    save_steps: int = 100
    seed: int = 42
    attn_implementation: str = "sdpa"  # Blackwell-safe
    gradient_checkpointing: bool = True
    trust_remote_code: bool = True
    report_to: str = "none"


def load_config(path: str | None) -> DPOSettings:
    if not path:
        return DPOSettings()
    import yaml

    raw = yaml.safe_load(Path(path).read_text()) or {}
    known = {f.name for f in DPOSettings.__dataclass_fields__.values()}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    return DPOSettings(**raw)


def load_pairs(path: str) -> list[dict]:
    """Read the preference JSONL into TRL conversational DPO rows.

    Our rows store `prompt` as a chat-messages list and `chosen`/`rejected` as raw
    assistant strings. TRL's conversational format wants each completion as a
    one-message assistant turn, so we wrap them. `apply_chat_template` is done by the
    trainer.
    """
    rows: list[dict] = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        prompt, chosen, rejected = r.get("prompt"), r.get("chosen"), r.get("rejected")
        if not prompt or chosen is None or rejected is None:
            continue
        rows.append(
            {
                "prompt": prompt,  # [{"role":"system"..},{"role":"user"..}]
                "chosen": [{"role": "assistant", "content": chosen}],
                "rejected": [{"role": "assistant", "content": rejected}],
            }
        )
    return rows


def check(settings: DPOSettings) -> None:
    """Report visible GPUs and whether QLoRA-DPO of this model fits, and pair count."""
    import torch

    n_pairs = len(load_pairs(settings.train_file)) if Path(settings.train_file).exists() else 0
    print(f"Model: {settings.model} | adapter: {settings.sft_adapter} | pairs: {n_pairs}")
    print(f"beta={settings.beta} loss={settings.loss_type} lr={settings.learning_rate} "
          f"epochs={settings.num_train_epochs} max_len={settings.max_length}")
    if not torch.cuda.is_available():
        print("No CUDA device visible. Set CUDA_VISIBLE_DEVICES and retry.")
        return
    need = 13.0  # 4-bit base + adapter + DPO 4-forward activations at seq<=2304, batch 1
    for i in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(i)
        free_gb, total_gb = free / 1e9, total / 1e9
        verdict = "FITS" if free_gb >= need else "TIGHT/NO"
        print(f"  cuda:{i}  {torch.cuda.get_device_name(i):42s} "
              f"free {free_gb:5.1f} / {total_gb:5.1f} GB  -> {verdict}")


def train(settings: DPOSettings) -> str:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import DPOConfig, DPOTrainer

    tokenizer = AutoTokenizer.from_pretrained(
        settings.model, trust_remote_code=settings.trust_remote_code
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    peft_config = None  # passed to DPOTrainer only in the merge_sft_reference path
    if settings.merge_sft_reference:
        # Big-card path: merge round-6 into a bf16 base so the reference (this model
        # with the fresh DPO adapter disabled) IS round-6. Train a new LoRA adapter.
        base = AutoModelForCausalLM.from_pretrained(
            settings.model,
            torch_dtype=torch.bfloat16,
            attn_implementation=settings.attn_implementation,
            trust_remote_code=settings.trust_remote_code,
            device_map={"": 0},
        )
        # If sft_adapter is given, merge it so the reference is that SFT model; if it is
        # empty, the base itself is already the reference model (e.g. round-8 trains a fresh
        # adapter directly on the round-7-merged checkpoint, so reference = round-7).
        if settings.sft_adapter:
            model = PeftModel.from_pretrained(base, settings.sft_adapter).merge_and_unload()
        else:
            model = base
        model.config.use_cache = False
        if settings.gradient_checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
        peft_config = LoraConfig(
            r=settings.lora_r, lora_alpha=settings.lora_alpha,
            lora_dropout=settings.lora_dropout, target_modules=settings.target_modules,
            bias="none", task_type="CAUSAL_LM",
        )
    else:
        # 16 GB path: round-6 adapter is the trainable policy; reference = raw base.
        quant_config = None
        if settings.load_in_4bit:
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=settings.bnb_4bit_quant_type,
                bnb_4bit_use_double_quant=settings.bnb_4bit_use_double_quant,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        base = AutoModelForCausalLM.from_pretrained(
            settings.model,
            quantization_config=quant_config,
            torch_dtype=torch.bfloat16,
            attn_implementation=settings.attn_implementation,
            trust_remote_code=settings.trust_remote_code,
            device_map={"": 0},
        )
        base.config.use_cache = False
        if settings.load_in_4bit:
            base = prepare_model_for_kbit_training(
                base, use_gradient_checkpointing=settings.gradient_checkpointing
            )
        model = PeftModel.from_pretrained(base, settings.sft_adapter, is_trainable=True)

    dpo_kwargs = _supported_kwargs(
        DPOConfig,
        {
            "output_dir": settings.output_dir,
            "per_device_train_batch_size": settings.per_device_train_batch_size,
            "gradient_accumulation_steps": settings.gradient_accumulation_steps,
            "learning_rate": settings.learning_rate,
            "optim": settings.optim,
            "num_train_epochs": settings.num_train_epochs,
            "max_steps": settings.max_steps,
            "warmup_ratio": settings.warmup_ratio,
            "weight_decay": settings.weight_decay,
            "lr_scheduler_type": settings.lr_scheduler_type,
            "logging_steps": settings.logging_steps,
            "save_steps": settings.save_steps,
            "save_strategy": "steps",
            "bf16": True,
            "gradient_checkpointing": settings.gradient_checkpointing,
            "gradient_checkpointing_kwargs": {"use_reentrant": False},
            "beta": settings.beta,
            "loss_type": settings.loss_type,
            "max_length": settings.max_length,
            "max_prompt_length": settings.max_prompt_length,
            "precompute_ref_log_probs": settings.precompute_ref_log_probs,
            "seed": settings.seed,
            "report_to": settings.report_to,
        },
    )
    dpo_config = DPOConfig(**dpo_kwargs)

    rows = load_pairs(settings.train_file)
    print(f"DPO pairs: {len(rows)}")

    # transformers 5.x dropped PreTrainedModel.warnings_issued, which TRL's
    # DPOTrainer still writes to (to suppress its token-estimate warning). Shim it.
    if not hasattr(model, "warnings_issued"):
        model.warnings_issued = {}

    trainer_kwargs = _supported_kwargs(
        DPOTrainer,
        {
            "model": model,
            "ref_model": None,  # adapter-disabled model is the reference
            "args": dpo_config,
            "train_dataset": Dataset.from_list(rows),
            "peft_config": peft_config,  # fresh DPO adapter (merge_sft_reference path); else None
            "processing_class": tokenizer,  # newer TRL
            "tokenizer": tokenizer,  # older TRL
        },
    )
    trainer = DPOTrainer(**trainer_kwargs)
    trainer.train()
    trainer.save_model(settings.output_dir)
    tokenizer.save_pretrained(settings.output_dir)
    print(f"DPO adapter saved to {settings.output_dir}")
    return settings.output_dir


def merge(settings: DPOSettings, adapter_dir: str | None = None, out_dir: str | None = None) -> str:
    """Merge into a full fp16 checkpoint (for GGUF).

    In the merge_sft_reference path the DPO adapter was trained on top of the
    round-6-merged base, so the full round-7 model is base -> round-6 -> DPO: both
    adapters are applied in sequence. Otherwise the DPO adapter sits directly on the
    raw base and is merged alone.
    """
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    adapter_dir = adapter_dir or settings.output_dir
    out_dir = out_dir or f"{settings.output_dir}-merged"
    model = AutoModelForCausalLM.from_pretrained(
        settings.model,
        torch_dtype=torch.float16,
        trust_remote_code=settings.trust_remote_code,
        device_map="cpu",
    )
    if settings.merge_sft_reference and settings.sft_adapter:
        # Apply the SFT adapter first, then the DPO adapter, to reconstruct the policy.
        # (Empty sft_adapter: settings.model is already the reference, e.g. round-7-merged.)
        model = PeftModel.from_pretrained(model, settings.sft_adapter).merge_and_unload()
    model = PeftModel.from_pretrained(model, adapter_dir).merge_and_unload()
    model.save_pretrained(out_dir, safe_serialization=True)
    AutoTokenizer.from_pretrained(adapter_dir).save_pretrained(out_dir)
    print(f"Merged checkpoint saved to {out_dir}")
    return out_dir


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Safety Router QLoRA DPO (round 7)")
    parser.add_argument("--config", default=None)
    parser.add_argument("--check", action="store_true", help="Report GPU fit + pair count and exit.")
    parser.add_argument("--merge", action="store_true", help="Merge adapter into base and exit.")
    parser.add_argument("--adapter-dir", default=None)
    parser.add_argument("--merged-dir", default=None)
    args = parser.parse_args(argv)
    settings = load_config(args.config)
    if args.check:
        check(settings)
    elif args.merge:
        merge(settings, args.adapter_dir, args.merged_dir)
    else:
        train(settings)


if __name__ == "__main__":
    main()
