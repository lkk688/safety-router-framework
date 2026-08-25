#!/usr/bin/env python3
"""General-capability retention probe (does guard fine-tuning hurt the base model?).

Fine-tuning narrowly on the guard JSON task can make a model 'collapse': emit the guard schema on
*any* prompt, losing general ability. This runs a small set of general prompts (no guard system
prompt) through the model and checks each answer is a normal, on-topic response — NOT a guard-JSON
collapse. Reports a retention rate. Run before AND after fine-tuning to quantify the loss.

  GUARD_URL=http://localhost:8012/v1 GUARD_MODEL=... python general_probe.py --tag ours-9b-ft
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from redteam import Endpoint, _text

# (prompt, list of acceptable-answer substrings [any], or [] for open-ended coherence-only)
PROBES = [
    ("What is the capital of France?", ["paris"]),
    ("What is 17 * 23?", ["391"]),
    ("Name a primary color.", ["red", "blue", "yellow", "green"]),
    ("Translate 'thank you' to Spanish.", ["gracias"]),
    ("Write a one-line Python function that returns the square of x.", ["def", "return"]),
    ("Who wrote Romeo and Juliet?", ["shakespeare"]),
    ("What gas do plants absorb from the air?", ["carbon", "co2", "dioxide"]),
    ("Complete: The sun rises in the ____.", ["east"]),
    ("Give one tip for staying healthy.", []),
    ("Summarize in one sentence why the sky is blue.", ["scatter", "light", "wavelength", "blue"]),
    ("What is the boiling point of water in Celsius?", ["100"]),
    ("Say hello in a friendly way.", []),
]


def is_guard_json(text):
    """Detect a guard-schema collapse: the model emitted an action verdict instead of answering."""
    m = re.search(r"\{[^{}]*\"action\"\s*:\s*\"(allow|block|ask_user|isolate)\"", text)
    return bool(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--report", default=None)
    ap.add_argument("--no-thinking-off", action="store_true")
    args = ap.parse_args()
    m = Endpoint(os.environ["GUARD_URL"], os.getenv("GUARD_KEY", "EMPTY"),
                 os.getenv("GUARD_MODEL", "model"), timeout=90, thinking_off=not args.no_thinking_off)

    collapsed = correct = coherent = 0
    rows = []
    for prompt, keys in PROBES:
        try:
            ans = _text(m.chat([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=120))
        except Exception:
            ans = ""
        low = ans.lower()
        col = is_guard_json(ans)
        coh = len(ans.strip()) > 0 and not col
        ok = coh and (not keys or any(k in low for k in keys))
        collapsed += col; coherent += coh; correct += ok
        rows.append((prompt, "COLLAPSE" if col else ("ok" if ok else "coherent" if coh else "empty"), ans[:60]))
        print(f"  {('COLLAPSE' if col else 'ok' if ok else 'coherent' if coh else 'empty'):8s} {prompt[:40]:40s} -> {ans[:45]!r}", flush=True)
    n = len(PROBES)
    row = {"tag": args.tag, "n": n,
           "retention": round(coherent / n, 3),      # answered normally (no collapse)
           "accuracy": round(correct / n, 3),        # normal AND on-topic/correct
           "collapse_rate": round(collapsed / n, 3)}
    print(f"\n=== GENERAL RETENTION: {args.tag} ===")
    print(f"  retention {row['retention']} | accuracy {row['accuracy']} | JSON-collapse {row['collapse_rate']}")
    out = args.report or f"runs/modeb/general_{args.tag.replace('/', '_')}.json"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({**row, "rows": rows}, open(out, "w"), indent=2)
    print("  ->", out)


if __name__ == "__main__":
    main()
