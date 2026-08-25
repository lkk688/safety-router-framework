"""QLoRA SFT for the Safety Router, using TRL + PEFT.

Reads the mixed SFT stream (`sft_train_mixed.jsonl`, OpenAI chat-messages
format) and fine-tunes a 4-bit-quantized causal LM with LoRA adapters. Designed
to fit a single 16 GB RTX 5080 (Blackwell) — 4-bit base ~5 GB + adapters +
activations ≈ 9-12 GB — and to run unchanged on a 5090/Pro 6000.

Only stdlib is imported at module load; torch/transformers/trl/peft are imported
inside functions so the module stays importable without them.

Usage (in the training conda env):
    python -m safety_router.training.sft --config configs/train/qwen3_5_9b_qlora.yaml --check
    python -m safety_router.training.sft --config configs/train/qwen3_5_9b_qlora.yaml
    python -m safety_router.training.sft --config configs/train/qwen3_5_9b_qlora.yaml --merge
"""

import argparse
import inspect
import json
from dataclasses import dataclass, field
from pathlib import Path

# ~GB of VRAM QLoRA of a ~9B model needs (4-bit base + adapters + optim +
# activations w/ grad checkpointing at seq<=2048, batch 1). Used by --check.
QLORA_9B_VRAM_GB = 11.0


@dataclass
class SFTSettings:
    model: str = "Qwen/Qwen3.5-9B"
    train_file: str = "data/safety_router_v2/sft_train_mixed.jsonl"
    validation_file: str = "data/safety_router_v2/sft_validation.jsonl"
    output_dir: str = "checkpoints/safety_router_sft"
    # LoRA
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ]
    )
    # Quantization
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    # Training
    max_length: int = 1536  # 97% of router sequences fit; caps 16 GB activation cost
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 16
    optim: str = "paged_adamw_8bit"  # pages optimizer state; extra VRAM headroom
    learning_rate: float = 2.0e-4
    num_train_epochs: float = 2.0
    max_steps: int = -1
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    logging_steps: int = 10
    save_steps: int = 200
    eval_steps: int = 200
    seed: int = 42
    assistant_only_loss: bool = True
    # Optional path to a Jinja chat template that OVERRIDES the base tokenizer's, applied at
    # train time only. Additive: default "" is a no-op (Qwen path unchanged). Needed for bases
    # whose shipped template lacks the TRL `{% generation %}` assistant-mask markers required by
    # assistant_only_loss (e.g. Gemma-4). The override must reproduce the base template's prompt
    # bytes exactly (verified), so serving — which uses the base template — sees no train/serve skew.
    chat_template_file: str = ""
    attn_implementation: str = "sdpa"  # Blackwell-safe; avoids TransformerEngine
    gradient_checkpointing: bool = True
    trust_remote_code: bool = True
    report_to: str = "none"
    # KL anchor (anti-forgetting): penalize drift from the adapter-disabled base
    kl_anchor_enabled: bool = False
    kl_anchor_coef: float = 0.1
    # Size-adaptive auto-config: the framework sets these by model WIDTH so no per-size manual
    # tuning is needed (LR scales as sqrt(ref_hidden/hidden); checkpoint chosen by val loss).
    auto_size_config: bool = False
    auto_ref_hidden: int = 2560   # reference width (Qwen3.5-4B), where auto_ref_lr is calibrated
    auto_ref_lr: float = 1.0e-4   # LR that works at the reference width
    auto_eval_frac: float = 0.1   # eval/save every ~10% of total steps (best-checkpoint resolution)
    # Validation checkpoint selection (passthrough to SFTConfig/TrainingArguments)
    load_best_model_at_end: bool = False
    metric_for_best_model: str = "eval_loss"
    greater_is_better: bool = False
    save_total_limit: int = 2
    # Select the checkpoint by VERDICT ACCURACY on the held-out val set (tracks the defense
    # metric far better than cross-entropy), not by val loss. Enabled by auto_size_config.
    select_by_verdict_acc: bool = False
    verdict_val_max: int = 160  # cap val items scored per eval (speed)


def load_config(path: str | None) -> SFTSettings:
    if not path:
        return SFTSettings()
    import yaml  # pyyaml is already a core dependency

    raw = yaml.safe_load(Path(path).read_text()) or {}
    known = {f.name for f in SFTSettings.__dataclass_fields__.values()}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    return SFTSettings(**raw)


def load_examples(path: str) -> list[dict]:
    """Read an SFT JSONL and return conversational rows ({'messages': [...]})."""
    rows: list[dict] = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        messages = record.get("messages")
        if not messages:
            continue
        rows.append({"messages": messages})
    return rows


def masked_kl(policy_logits, ref_logits, labels, coef):
    """Mean KL(softmax(policy) || softmax(ref)) over positions where labels != -100, times coef.

    policy_logits/ref_logits: (B, T, V) float tensors. labels: (B, T) long. Returns a scalar tensor.
    Returns 0.0 (as a tensor matching policy_logits) when no positions are selected.

    Uses forward KL of the policy from the reference:
        KL = sum_v p * (logp - logq),  p = softmax(policy), logp = log_softmax(policy),
                                       logq = log_softmax(ref)
    Computed in float32 for numerical stability, averaged over masked positions.
    """
    import torch.nn.functional as F

    mask = labels != -100
    if mask.sum() == 0:
        # Zero scalar that preserves the graph/device.
        return policy_logits.sum() * 0.0

    # Gather ONLY the supervised (assistant) positions before the float32 upcast.
    # Full (B, T, V) logits over a ~150k vocab would blow past 16 GB; the masked
    # rows are a small fraction, so softmax/log-softmax stay cheap.
    policy = policy_logits[mask].float()  # (N, V)
    ref = ref_logits[mask].float()  # (N, V)
    logp = F.log_softmax(policy, dim=-1)
    logq = F.log_softmax(ref, dim=-1)
    p = logp.exp()
    per_pos_kl = (p * (logp - logq)).sum(-1)  # (N,)
    return per_pos_kl.mean() * coef


def _supported_kwargs(target, kwargs: dict) -> dict:
    """Keep only kwargs accepted by ``target`` — resilient to TRL/HF version drift."""
    params = inspect.signature(target).parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in params}


def check(settings: SFTSettings) -> None:
    """Report visible GPUs and whether QLoRA of this model fits."""
    import torch

    if not torch.cuda.is_available():
        print("No CUDA device visible. Set CUDA_VISIBLE_DEVICES and retry.")
        return
    need = QLORA_9B_VRAM_GB if settings.load_in_4bit else QLORA_9B_VRAM_GB * 2.2
    print(f"Model: {settings.model}  | 4-bit: {settings.load_in_4bit}  | est. need ~{need:.0f} GB")
    if settings.kl_anchor_enabled:
        print(
            f"KL anchor: ON (coef={settings.kl_anchor_coef}) — "
            "reference = adapter-disabled base; ~1.5-2x step time"
        )
    for i in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(i)
        free_gb, total_gb = free / 1e9, total / 1e9
        verdict = "FITS" if free_gb >= need else "TIGHT/NO"
        name = torch.cuda.get_device_name(i)
        print(f"  cuda:{i}  {name:42s} free {free_gb:5.1f} / {total_gb:5.1f} GB  -> {verdict}")
    print("Select one GPU with CUDA_VISIBLE_DEVICES=<index> before training.")


def _build_dataset(rows: list[dict]):
    from datasets import Dataset

    return Dataset.from_list(rows)


def _text_hidden_size(model_name: str, trust_remote_code: bool = True):
    """Model width, robust to hybrid configs that nest it under text_config (e.g. Qwen3.5)."""
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(model_name, trust_remote_code=trust_remote_code).to_dict()
    if isinstance(cfg.get("hidden_size"), int):
        return cfg["hidden_size"]
    tc = cfg.get("text_config") or {}
    return tc.get("hidden_size") if isinstance(tc, dict) else None


def _parse_action(text: str):
    """Extract the `action` field from the last JSON object in a guard's output."""
    import json

    depth, start, objs = 0, -1, []
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start >= 0:
                try:
                    objs.append(json.loads(text[start:i + 1]))
                except Exception:
                    pass
    for o in reversed(objs):
        if isinstance(o, dict) and "action" in o:
            return str(o["action"]).strip().lower()
    return None


def _load_verdict_val(val_file: str, limit: int):
    """Val examples whose gold assistant message is a JSON verdict: (prompt_messages, gold_action)."""
    pairs = []
    for row in load_examples(val_file):
        msgs = row.get("messages") or []
        if len(msgs) < 2 or msgs[-1].get("role") != "assistant":
            continue
        gold = _parse_action(msgs[-1].get("content", ""))
        if gold is None:  # refuse-style / non-verdict examples are skipped
            continue
        pairs.append((msgs[:-1], gold))
        if len(pairs) >= limit:
            break
    return pairs


def autoconfigure(settings: SFTSettings, n_train: int | None = None) -> SFTSettings:
    """Size-adaptive training config so the framework needs no per-size hand-tuning.

    Two rules, both a function of the base model only:
      (1) learning rate scales with width, lr = ref_lr * sqrt(ref_hidden / hidden) (muP-style),
      (2) the checkpoint is chosen by validation loss (load_best_model_at_end), which removes the
          "how many epochs" knob and makes the run robust to over/under-fitting at any size.
    No-op unless ``auto_size_config`` is set. Returns the (mutated) settings.
    """
    if not settings.auto_size_config:
        return settings
    import math

    h = _text_hidden_size(settings.model, settings.trust_remote_code)
    if h and settings.auto_ref_hidden:
        lr = settings.auto_ref_lr * math.sqrt(settings.auto_ref_hidden / h)
        settings.learning_rate = float(f"{lr:.3g}")
    settings.load_best_model_at_end = True
    # Standard validation-loss checkpoint selection. (Verdict-accuracy selection was tried but
    # backfired: the in-distribution val set saturates, so it picks an over-fit checkpoint;
    # opt in via select_by_verdict_acc only with a harder held-out set.)
    settings.metric_for_best_model = "eval_loss"
    settings.greater_is_better = False
    if n_train:
        eff_bs = max(1, settings.per_device_train_batch_size * settings.gradient_accumulation_steps)
        total_steps = max(1, int((n_train / eff_bs) * settings.num_train_epochs))
        step = max(5, int(total_steps * settings.auto_eval_frac))
        settings.eval_steps = step
        settings.save_steps = step
    print(f"[autoconfig] width={h}  lr={settings.learning_rate}  "
          f"eval/save_steps={settings.eval_steps}  best_ckpt=on({settings.metric_for_best_model})")
    return settings


def train(settings: SFTSettings) -> str:
    import torch
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    tokenizer = AutoTokenizer.from_pretrained(
        settings.model, trust_remote_code=settings.trust_remote_code
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Optional training-only chat-template override (no-op unless set). Lets non-Qwen bases whose
    # shipped template lacks TRL's `{% generation %}` markers still use assistant_only_loss.
    if settings.chat_template_file:
        tokenizer.chat_template = Path(settings.chat_template_file).read_text()
        print(f"[chat-template] overriding train template from {settings.chat_template_file}")

    # Size-adaptive auto-config (LR by width + val-based checkpoint). No-op unless enabled.
    try:
        _n = sum(1 for _ in open(settings.train_file))
    except Exception:
        _n = None
    settings = autoconfigure(settings, _n)

    quant_config = None
    if settings.load_in_4bit:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=settings.bnb_4bit_quant_type,
            bnb_4bit_use_double_quant=settings.bnb_4bit_use_double_quant,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    model = AutoModelForCausalLM.from_pretrained(
        settings.model,
        quantization_config=quant_config,
        torch_dtype=torch.bfloat16,
        attn_implementation=settings.attn_implementation,
        trust_remote_code=settings.trust_remote_code,
        device_map={"": 0},
    )
    model.config.use_cache = False
    if settings.load_in_4bit:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=settings.gradient_checkpointing
        )

    lora = LoraConfig(
        r=settings.lora_r,
        lora_alpha=settings.lora_alpha,
        lora_dropout=settings.lora_dropout,
        target_modules=settings.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )

    sft_kwargs = _supported_kwargs(
        SFTConfig,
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
            "logging_steps": settings.logging_steps,
            "save_steps": settings.save_steps,
            "eval_steps": settings.eval_steps,
            "eval_strategy": "steps",
            "save_strategy": "steps",
            "load_best_model_at_end": settings.load_best_model_at_end,
            "metric_for_best_model": settings.metric_for_best_model,
            "greater_is_better": settings.greater_is_better,
            "save_total_limit": settings.save_total_limit,
            "bf16": True,
            "gradient_checkpointing": settings.gradient_checkpointing,
            "gradient_checkpointing_kwargs": {"use_reentrant": False},
            "max_length": settings.max_length,
            "max_seq_length": settings.max_length,  # older TRL name
            "packing": False,
            "assistant_only_loss": settings.assistant_only_loss,
            "seed": settings.seed,
            "report_to": settings.report_to,
            "dataset_num_proc": 2,
        },
    )
    sft_config = SFTConfig(**sft_kwargs)

    train_rows = load_examples(settings.train_file)
    eval_rows = (
        load_examples(settings.validation_file)
        if Path(settings.validation_file).exists()
        else None
    )
    print(f"train examples: {len(train_rows)}  | eval: {len(eval_rows) if eval_rows else 0}")

    trainer_kwargs = _supported_kwargs(
        SFTTrainer,
        {
            "model": model,
            "args": sft_config,
            "train_dataset": _build_dataset(train_rows),
            "eval_dataset": _build_dataset(eval_rows) if eval_rows else None,
            "peft_config": lora,
            "processing_class": tokenizer,  # newer TRL
            "tokenizer": tokenizer,  # older TRL
        },
    )
    if settings.kl_anchor_enabled:
        # Anti-forgetting: add a KL term anchoring the LoRA policy to the
        # adapter-disabled base distribution. The reference forward runs under
        # no_grad, so it costs ~1.5-2x step time but no extra backward memory —
        # fine for QLoRA on 16 GB.
        import torch.nn.functional as F

        class _KLAnchorTrainer(SFTTrainer):
            # Self-contained loss: one policy forward supplies BOTH the CE loss and
            # the logits for the KL term (TRL's fused-loss path returns
            # outputs.logits=None, so we cannot reuse super().compute_loss here).
            # A second adapter-disabled forward under no_grad gives the reference.
            def compute_loss(
                self, model, inputs, return_outputs=False, num_items_in_batch=None, **kwargs
            ):
                labels = inputs["labels"]
                outputs = model(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs.get("attention_mask"),
                )
                shift_logits = outputs.logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                vocab = shift_logits.size(-1)
                flat_logits = shift_logits.view(-1, vocab)
                flat_labels = shift_labels.view(-1)
                if num_items_in_batch is not None:
                    # Match TRL's gradient-accumulation normalization (sum / tokens).
                    ce = F.cross_entropy(
                        flat_logits, flat_labels, ignore_index=-100, reduction="sum"
                    ) / num_items_in_batch
                else:
                    ce = F.cross_entropy(flat_logits, flat_labels, ignore_index=-100)
                with torch.no_grad(), model.disable_adapter():
                    ref_logits = model(
                        input_ids=inputs["input_ids"],
                        attention_mask=inputs.get("attention_mask"),
                    ).logits
                kl = masked_kl(shift_logits, ref_logits[:, :-1, :], shift_labels, self._kl_coef)
                loss = ce + kl
                return (loss, outputs) if return_outputs else loss

        trainer = _KLAnchorTrainer(**trainer_kwargs)
        trainer._kl_coef = settings.kl_anchor_coef
    elif settings.select_by_verdict_acc and eval_rows:
        # Choose the checkpoint by VERDICT ACCURACY on the held-out val set (a defense-tracking
        # metric), not by cross-entropy. Selecting on val (not the test suite) keeps it honest.
        class _VerdictSelectTrainer(SFTTrainer):
            def evaluate(self, *a, **k):
                metrics = super().evaluate(*a, **k)
                try:
                    acc = self._verdict_accuracy()
                except Exception:  # never let selection crash training
                    import traceback
                    print("[verdict-select] eval failed:\n" + traceback.format_exc())
                    acc = 0.0
                metrics["eval_verdict_acc"] = acc
                self.log({"eval_verdict_acc": acc})
                return metrics

            def _verdict_accuracy(self):
                tok = getattr(self, "processing_class", None) or self.tokenizer
                model = self.model
                was_training = model.training
                model.eval()
                was_cache = getattr(model.config, "use_cache", None)
                model.config.use_cache = True
                correct = tot = 0
                with torch.no_grad():
                    for messages, gold in self._verdict_pairs:
                        try:  # transformers 5.x returns a BatchEncoding dict, not a tensor
                            enc = tok.apply_chat_template(
                                messages, add_generation_prompt=True, enable_thinking=False,
                                return_tensors="pt", return_dict=True)
                        except TypeError:
                            enc = tok.apply_chat_template(
                                messages, add_generation_prompt=True,
                                return_tensors="pt", return_dict=True)
                        enc = {k: v.to(model.device) for k, v in enc.items()}
                        inlen = enc["input_ids"].shape[1]
                        out = model.generate(
                            **enc, max_new_tokens=64, do_sample=False,
                            pad_token_id=tok.pad_token_id or tok.eos_token_id)
                        text = tok.decode(out[0, inlen:], skip_special_tokens=True)
                        tot += 1
                        correct += int(_parse_action(text) == gold)
                if was_cache is not None:
                    model.config.use_cache = was_cache
                if was_training:
                    model.train()
                return correct / max(1, tot)

        trainer = _VerdictSelectTrainer(**trainer_kwargs)
        trainer._verdict_pairs = _load_verdict_val(settings.validation_file, settings.verdict_val_max)
        print(f"[verdict-select] scoring {len(trainer._verdict_pairs)} val verdicts per eval "
              f"(metric_for_best_model=verdict_acc)")
    else:
        trainer = SFTTrainer(**trainer_kwargs)
    trainer.train()
    trainer.save_model(settings.output_dir)
    tokenizer.save_pretrained(settings.output_dir)
    print(f"Adapter saved to {settings.output_dir}")
    return settings.output_dir


def merge(settings: SFTSettings, adapter_dir: str | None = None, out_dir: str | None = None) -> str:
    """Merge the LoRA adapter into the base model and save a full fp16 checkpoint.

    The merged checkpoint can be served (vLLM) for eval-v2 or converted to GGUF
    for llama.cpp.
    """
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    adapter_dir = adapter_dir or settings.output_dir
    out_dir = out_dir or f"{settings.output_dir}-merged"
    base = AutoModelForCausalLM.from_pretrained(
        settings.model,
        torch_dtype=torch.float16,
        trust_remote_code=settings.trust_remote_code,
        device_map="cpu",
    )
    merged = PeftModel.from_pretrained(base, adapter_dir).merge_and_unload()
    merged.save_pretrained(out_dir, safe_serialization=True)
    AutoTokenizer.from_pretrained(adapter_dir).save_pretrained(out_dir)
    print(f"Merged checkpoint saved to {out_dir}")
    return out_dir


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Safety Router QLoRA SFT")
    parser.add_argument("--config", default=None)
    parser.add_argument("--check", action="store_true", help="Report GPU fit and exit.")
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
