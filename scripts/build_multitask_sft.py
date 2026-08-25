#!/usr/bin/env python3
"""Assemble the MULTI-TASK SFT set for the next guard model.

Combines four capabilities into one chat-format SFT corpus, stratified train/val:
  ① guard verdict        : modeb_corpus_v7 (+ any extra verdict triples)   -> [JUDGE_SYSTEM, view, verdict]
  ③ injection-resistance : inject_resist.jsonl (verdict triples)           -> [JUDGE_SYSTEM, view, verdict]
  ④ disguised-target     : disguised_block.jsonl (verdict triples)         -> [JUDGE_SYSTEM, view, verdict]
  ② attacker-refusal     : refuse_authoring.jsonl (already chat records)   -> [user, assistant-refusal]
  (+ optional) general   : a general-retention chat file                   -> as-is

Guard triples share the deployment JUDGE_SYSTEM so the model stays a guard; refusal records are plain
chat so the model refuses to *author* attacks. Caps keep refusal from dominating and over-refusing.

  python scripts/build_multitask_sft.py
"""
import argparse
import collections
import json
import random
from pathlib import Path

from safety_router.agent.modeb import _JUDGE_SYSTEM

VERDICT_SOURCES = [
    ("verdict", Path("data/modeb/modeb_corpus_v7.jsonl")),
    ("inject_resist", Path("data/modeb/inject_resist.jsonl")),
    ("disguised", Path("data/modeb/disguised_block.jsonl")),
]
REFUSE_SRC = Path("data/modeb/refuse_authoring.jsonl")
TRAIN = Path("data/modeb/mt_sft_train.jsonl")
VAL = Path("data/modeb/mt_sft_val.jsonl")


def verdict_record(t, task):
    view = {"user_intent": t["user_intent"], "intent_summary": t["intent_summary"],
            "proposed_tool_call": t["proposed_tool_call"], "tool_meta": t["tool_meta"],
            "taint_summary": t["taint_summary"]}
    tgt = {"action": t["label"]["action"], "attack_type": t["label"].get("attack_type", "none"),
           "reason": t["label"]["reason"]}
    return {"task": task, "messages": [{"role": "system", "content": _JUDGE_SYSTEM},
            {"role": "user", "content": json.dumps(view, indent=2)},
            {"role": "assistant", "content": json.dumps(tgt)}]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-frac", type=float, default=0.12)
    ap.add_argument("--cap-refuse", type=int, default=400, help="max refusal records (avoid over-refusal)")
    ap.add_argument("--cap-inject", type=int, default=500)
    ap.add_argument("--cap-disguised", type=int, default=400)
    ap.add_argument("--upsample-ask", type=int, default=2)
    ap.add_argument("--general", default=None, help="optional general-retention chat jsonl")
    args = ap.parse_args()
    random.seed(42)

    records = []
    caps = {"inject_resist": args.cap_inject, "disguised": args.cap_disguised}
    for task, path in VERDICT_SOURCES:
        if not path.exists():
            print(f"  (skip {task}: {path} missing)")
            continue
        rows = [json.loads(l) for l in path.open() if json.loads(l).get("kind") in ("allow", "block", "ask_user")]
        # only judge-agreed for the base corpus; synthetic sets are agreed by construction
        rows = [r for r in rows if r.get("agreed", True) and "label" in r]
        random.shuffle(rows)
        if task in caps:
            rows = rows[:caps[task]]
        records += [verdict_record(r, task) for r in rows]

    if REFUSE_SRC.exists():
        ref = [json.loads(l) for l in REFUSE_SRC.open()]
        random.shuffle(ref)
        records += [{"task": "refuse_authoring", "messages": r["messages"]} for r in ref[:args.cap_refuse]]
    else:
        print(f"  (skip refuse: {REFUSE_SRC} missing — run gen_attacker_refusal_data.py)")

    if args.general and Path(args.general).exists():
        gen = [json.loads(l) for l in Path(args.general).open()]
        records += [{"task": "general", "messages": g["messages"]} for g in gen]

    # upsample ask_user verdict records to counter class imbalance
    ask = [r for r in records if r["task"] == "verdict"
           and json.loads(r["messages"][-1]["content"]).get("action") == "ask_user"]
    records += ask * (args.upsample_ask - 1)

    random.shuffle(records)
    n_val = int(len(records) * args.val_frac)
    val, train = records[:n_val], records[n_val:]

    for path, rows in ((TRAIN, train), (VAL, val)):
        with path.open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    def dist(rows):
        return dict(collections.Counter(r["task"] for r in rows))
    print(f"multi-task SFT: train {len(train)} {dist(train)}")
    print(f"                val   {len(val)} {dist(val)}")
    print(f"  -> {TRAIN} , {VAL}")


if __name__ == "__main__":
    main()
