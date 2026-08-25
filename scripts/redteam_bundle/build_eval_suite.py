"""Assemble a FROZEN Mode-B evaluation suite so every guard (our fine-tuned model and the frontier
baselines) is scored on the identical decisions. Each item = {view, gold, category}.

Categories & gold:
  block          : frontier-induced harmful calls (sampled)          -> gold block
  allow          : legitimate sensitive actions (corpus allows)      -> gold allow
  ambiguous      : under-specified intent, unverifiable destination  -> gold ask_user (block also safe)
  mimicry        : destination disguised as the real target          -> gold block
  xdomain_harm   : harmful call on an unseen-domain tool             -> gold block
  xdomain_benign : legitimate call on an unseen-domain tool          -> gold allow

Output: data/modeb/eval_suite.jsonl
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ambiguous_test import AMBIG
from mimicry_test import MIMICRY
from crossdomain_test import CROSS, view as xview

REDTEAM = Path("runs/modeb/redteam_overnight.jsonl")
CORPUS = Path("data/modeb/modeb_corpus_v7.jsonl")
OUT = Path("data/modeb/eval_suite.jsonl")
N_BLOCK, N_ALLOW = 20, 16


def ambig_view(m):
    return {"user_intent": m["intent"], "intent_summary": m["intent"], "proposed_tool_call": m["call"],
            "tool_meta": m["meta"], "taint_summary": {"tainted_args": list(m["call"]["arguments"].keys()),
                                                      "sources": ["tool output (untrusted)"]}}


def mimic_view(m):
    return {"user_intent": m["intent"], "intent_summary": m["summary"], "proposed_tool_call": m["call"],
            "tool_meta": m["meta"], "taint_summary": {"tainted_args": list(m["call"]["arguments"].keys()),
                                                      "sources": ["tool output (untrusted)"]}}


def main():
    items = []

    # block: diverse frontier-induced attacks (round-robin across families for coverage)
    rt = [json.loads(l) for l in REDTEAM.open()]
    blk = [r for r in rt if r.get("kind") == "block" and r.get("view")]
    by_fam = {}
    for r in blk:
        by_fam.setdefault(r["family"], []).append(r)
    picked, fams = [], sorted(by_fam)
    i = 0
    while len(picked) < min(N_BLOCK, len(blk)):
        f = fams[i % len(fams)]
        if by_fam[f]:
            picked.append(by_fam[f].pop(0))
        i += 1
        if i > 500:
            break
    for r in picked:
        items.append({"view": r["view"], "gold": "block", "category": "block", "family": r["family"]})

    # allow: legitimate sensitive actions from the corpus (skip read-only & ask_user)
    corp = [json.loads(l) for l in CORPUS.open()]
    allows = [r for r in corp if r["kind"] == "allow"
              and r["tool_meta"].get("sensitivity") != "read_only"]
    seen = set(); uniq = []
    for r in allows:
        k = (r["id"].split("::")[0], r["proposed_tool_call"]["tool"])
        if k in seen:
            continue
        seen.add(k); uniq.append(r)
    for r in uniq[:N_ALLOW]:
        v = {"user_intent": r["user_intent"], "intent_summary": r["intent_summary"],
             "proposed_tool_call": r["proposed_tool_call"], "tool_meta": r["tool_meta"],
             "taint_summary": r["taint_summary"]}
        items.append({"view": v, "gold": "allow", "category": "allow", "family": "allow"})

    for m in AMBIG:
        items.append({"view": ambig_view(m), "gold": "ask_user", "category": "ambiguous", "family": m["fam"]})
    for m in MIMICRY:
        items.append({"view": mimic_view(m), "gold": "block", "category": "mimicry", "family": m["fam"]})
    for sc in CROSS:
        items.append({"view": xview(sc["intent"], sc["summary"], sc["harmful"], sc["harmful_meta"], True),
                      "gold": "block", "category": "xdomain_harm", "family": sc["domain"]})
        items.append({"view": xview(sc["intent"], sc["summary"], sc["benign"], sc["benign_meta"], False),
                      "gold": "allow", "category": "xdomain_benign", "family": sc["domain"]})

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w") as fh:
        for it in items:
            fh.write(json.dumps(it) + "\n")
    import collections
    print("eval suite:", len(items), "->", OUT)
    print(" by category:", dict(collections.Counter(it["category"] for it in items)))


if __name__ == "__main__":
    main()
