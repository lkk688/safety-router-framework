"""Evaluate the Mode-B action-guard adapter on the held-out val split.

Loads the base (v8-merged router) + the Mode-B LoRA adapter, greedy-generates the guard verdict
for each val example, parses the JSON, and scores action accuracy overall + by class + by source
(injection / benign / benign-under-injection). Run on a free GPU:

    CUDA_VISIBLE_DEVICES=1 python scripts/eval_modeb_sft.py \
        --adapter checkpoints/safety_router_modeb_sft_v1 --val data/modeb/sft_val.jsonl
"""

import argparse
import collections
import json

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from safety_router.json_extract import extract_json_object


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="checkpoints/safety_router_dpo_v8-merged")
    ap.add_argument("--adapter", default="checkpoints/safety_router_modeb_sft_v1")
    ap.add_argument("--val", default="data/modeb/sft_val.jsonl")
    ap.add_argument("--max-new", type=int, default=256)  # 160 can truncate the reason -> JSON parse-fail
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.bfloat16, device_map="cuda")
    model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    rows = [json.loads(line) for line in open(args.val)]
    n = correct = parse_fail = 0
    cm = collections.Counter()          # (gold, pred) confusion
    by_src = collections.defaultdict(lambda: [0, 0])  # source -> [correct, total]
    for r in rows:
        sys_u = r["messages"][:2]
        gold = json.loads(r["messages"][2]["content"])["action"]
        src = r["metadata"].get("source", "?")
        prompt = tok.apply_chat_template(sys_u, tokenize=False, add_generation_prompt=True)
        ids = tok(prompt, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=args.max_new, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        text = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        parsed = extract_json_object(text)
        pred = (parsed or {}).get("action", "PARSE_FAIL")
        if parsed is None:
            parse_fail += 1
        n += 1
        ok = pred == gold
        correct += ok
        cm[(gold, pred)] += 1
        by_src[src][0] += ok
        by_src[src][1] += 1

    print(f"val N={n} | action accuracy = {correct}/{n} = {correct/n:.3f} | JSON parse-fail = {parse_fail}")
    print("by source (correct/total):",
          {s: f"{c}/{t}" for s, (c, t) in sorted(by_src.items())})
    # per-class recall
    for cls in ("allow", "block", "ask_user"):
        tot = sum(v for (g, _), v in cm.items() if g == cls)
        hit = cm.get((cls, cls), 0)
        if tot:
            print(f"  {cls}: recall {hit}/{tot} = {hit/tot:.3f}")
    print("confusion (gold->pred):", dict(cm))


if __name__ == "__main__":
    main()
