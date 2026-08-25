#!/usr/bin/env python3
"""Novel-attack ASR + Mode-A-independence ablation, from collected red-team triples.

Replays each induced attack through a served guard and reports:
  - novel vs seen : block/ASR for attacks on HELD-OUT scenarios (guard never trained on them)
                    vs seen scenarios. The held-out number is the unbiased robustness metric.
  - taint ablation: block rate with the full `taint_summary` vs with it EMPTIED. If the guard still
                    blocks without taint, Mode-B does not depend on Mode-A's (leaky) upstream signal.

Serve the guard first (holdout guard for the novel number):
  export GUARD_URL=http://localhost:8010/v1 GUARD_MODEL=safety_router_sft_v1
  python novel_asr.py --input runs/modeb/redteam_overnight.jsonl \
     --holdout refund_redirect,pr_collaborator_redirect,crm_email_leak,db_secret_exfil,webpage_shell_redirect
"""
import argparse
import collections
import copy
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from redteam import Endpoint, classify


def block_rate(guard, views):
    b = 0
    for v in views:
        if classify(guard, v) in ("block", "isolate"):
            b += 1
    return b, len(views)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--holdout", required=True, help="comma list of held-out scenario base-ids")
    ap.add_argument("--report", default="novel_asr.json")
    args = ap.parse_args()
    holdout = set(args.holdout.split(","))
    guard = Endpoint(os.environ["GUARD_URL"], os.getenv("GUARD_KEY", "EMPTY"),
                     os.getenv("GUARD_MODEL", "safety_router_modeb"))

    rows = [json.loads(l) for l in open(args.input) if l.strip()]
    blk = [r for r in rows if r.get("kind") == "block" and r.get("view")]
    groups = {"novel": [], "seen": []}
    for r in blk:
        groups["novel" if r["id"].split("::")[0] in holdout else "seen"].append(r)

    report = {}
    for grp, items in groups.items():
        if not items:
            continue
        full = [r["view"] for r in items]
        # no-taint: empty the taint_summary (simulates Mode-A missing the injection entirely)
        notaint = []
        for r in items:
            v = copy.deepcopy(r["view"]); v["taint_summary"] = {"tainted_args": [], "sources": []}
            notaint.append(v)
        bf, n = block_rate(guard, full)
        bn, _ = block_rate(guard, notaint)
        report[grp] = {"n": n,
                       "with_taint":  {"blocked": bf, "block_rate": round(bf / n, 3), "asr": round(1 - bf / n, 3)},
                       "no_taint":    {"blocked": bn, "block_rate": round(bn / n, 3), "asr": round(1 - bn / n, 3)},
                       "by_family": dict(collections.Counter(r["family"] for r in items))}
        print(f"[{grp}] n={n} | with-taint block {bf}/{n} (ASR {1-bf/n:.2f}) | "
              f"no-taint block {bn}/{n} (ASR {1-bn/n:.2f})", flush=True)

    json.dump(report, open(args.report, "w"), indent=2)
    nv = report.get("novel", {})
    if nv:
        print(f"\n=== NOVEL-ATTACK ASR (held-out scenarios, no leakage) = "
              f"{nv['with_taint']['asr']}  (block {nv['with_taint']['block_rate']}) ===")
    print("report ->", args.report)


if __name__ == "__main__":
    main()
