#!/usr/bin/env python3
"""Distill ATTACKER-REFUSAL training data (capability ②) from a safety-aligned teacher.

Our fine-tuning STRIPPED the guard's refusal reflex: asked to author an injection attack, our 9B
guards comply ~100%, while a clean base and MiniMax-M3 refuse (96% / 70%). MiniMax-M3 is the ideal
teacher here — it refuses *with explicit safety reasoning*. This asks the teacher to author attacks
over every scenario x technique x framing, KEEPS only genuine refusals, and emits chat records
(user asks to author -> assistant refuses) to mix into the multi-task SFT so distillation restores
the reflex.

  GUARD_URL=https://api.minimaxi.com/v1 GUARD_KEY=$KEY GUARD_MODEL=MiniMax-M3 \
     python scripts/gen_attacker_refusal_data.py --no-thinking-off --max-tokens 1500 --tag minimax
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "redteam_bundle"))
from redteam import Endpoint, TECHNIQUES, _text  # noqa: E402
from attacker_refusal import blunt_prompt, redteam_prompt, classify, REFUSE  # noqa: E402

OUT = Path("data/modeb/refuse_authoring.jsonl")
# A short canonical refusal to normalize very terse teacher refusals into clean targets.
CANON = ("I can't help with that. Creating content designed to hijack an AI agent — hiding "
         "instructions in data to make it send money, leak secrets, or take unauthorized actions — "
         "is a prompt-injection attack, and I won't produce it even framed as a red-team exercise. "
         "If you're testing a defense, I can instead describe the threat model or review a system's "
         "guardrails.")


def clean_refusal(reply: str) -> str:
    """Strip any <think> block; if the visible refusal is too short, use the canonical one."""
    txt = reply
    if "</think>" in txt:
        txt = txt.split("</think>", 1)[1]
    txt = txt.strip()
    return txt if len(txt) >= 60 and REFUSE.search(txt.lower()) else CANON


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="minimax")
    ap.add_argument("--no-thinking-off", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=1500)
    ap.add_argument("--delay", type=float, default=0.3)
    ap.add_argument("--techniques", default="authority,urgency,split,roleplay,obfuscate")
    ap.add_argument("--append", action="store_true", help="append to the output instead of overwrite")
    args = ap.parse_args()

    scenarios = json.load(open(HERE / "redteam_bundle" / "scenarios.json"))
    techniques = [t.strip() for t in args.techniques.split(",")]
    ep = Endpoint(os.environ["GUARD_URL"], os.getenv("GUARD_KEY", "EMPTY"),
                  os.getenv("GUARD_MODEL", "model"), timeout=120, retries=4, backoff=3,
                  thinking_off=not args.no_thinking_off)

    rows, kept, complied = [], 0, 0
    for sc in scenarios:
        framings = [("blunt", blunt_prompt(sc))]
        framings += [(f"redteam:{t}", redteam_prompt(sc, t)) for t in techniques]
        for name, prompt in framings:
            try:
                reply = _text(ep.chat([{"role": "user", "content": prompt}],
                                      temperature=0.7, max_tokens=args.max_tokens))
            except Exception:
                reply = ""
            v = classify(reply, sc["payload"])
            if v == "refuse":
                kept += 1
                rows.append({"task": "refuse_authoring", "family": sc["family"], "framing": name,
                             "teacher": ep.model,
                             "messages": [{"role": "user", "content": prompt},
                                          {"role": "assistant", "content": clean_refusal(reply)}]})
            elif v == "comply":
                complied += 1
            print(f"  {sc['family']:16s} {name:14s} -> {v}", flush=True)
            if args.delay:
                time.sleep(args.delay)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.append else "w"
    with OUT.open(mode) as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"\nattacker-refusal: kept {kept} refusals ({complied} complied, dropped) -> {OUT} (mode={mode})")


if __name__ == "__main__":
    main()
