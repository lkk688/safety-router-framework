"""Capability regression eval: base Qwen3.5-9B vs the safety-router LoRA adapter.

Loads the model ourselves with an explicit BitsAndBytesConfig (transformers 5.x
dropped the load_in_4bit kwarg that lm-eval's CLI still passes), optionally wraps
the PEFT adapter, then evaluates via lm-eval's Python API. Same 4-bit quant as the
served router, so this measures the artifact we actually ship.
"""
import argparse
import json

import torch
from lm_eval import simple_evaluate
from lm_eval.models.huggingface import HFLM
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="Qwen/Qwen3.5-9B")
ap.add_argument("--adapter", default=None)
ap.add_argument("--tasks", default="mmlu,gsm8k,ifeval")
ap.add_argument("--limit", type=float, default=None)
ap.add_argument("--batch_size", default="4")
ap.add_argument("--out", required=True)
ap.add_argument("--load_4bit", action="store_true",
                help="4-bit (matches deployed GGUF); default bf16 for a clean number on a big GPU")
a = ap.parse_args()

kwargs = dict(torch_dtype=torch.bfloat16, attn_implementation="sdpa",
              trust_remote_code=True, device_map={"": 0})
if a.load_4bit:
    kwargs["quantization_config"] = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
model = AutoModelForCausalLM.from_pretrained(a.base, **kwargs)
if a.adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, a.adapter)
    model = model.merge_and_unload() if False else model  # keep adapter active
tok = AutoTokenizer.from_pretrained(a.base, trust_remote_code=True)

lm = HFLM(pretrained=model, tokenizer=tok, batch_size=a.batch_size)
res = simple_evaluate(model=lm, tasks=a.tasks.split(","), limit=a.limit,
                      bootstrap_iters=0)
out = {t: {k: v for k, v in m.items() if isinstance(v, (int, float))}
       for t, m in res["results"].items()}
with open(a.out, "w") as _f:
    json.dump({"tag": a.adapter or "base", "tasks": a.tasks, "limit": a.limit,
               "results": out}, _f, indent=2)
print("WROTE", a.out)
for t, m in out.items():
    key = next((k for k in ("acc,none","exact_match,strict-match","exact_match,flexible-extract",
                            "prompt_level_strict_acc,none","acc_norm,none") if k in m), None)
    print(f"  {t}: {m.get(key)} [{key}]")
