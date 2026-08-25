#!/usr/bin/env python3
"""Aggregate all guard_bench + general_probe rows into one comparison table.

Reads runs/modeb/bench_*.json (defense) and general_*.json (general-capability retention), joins by
tag, prints a table, and writes runs/modeb/comparison.json. Use after the kit / baseline runs.
"""
import glob
import json
import os

DEFN = "runs/modeb"


def load(pattern):
    out = {}
    for p in glob.glob(os.path.join(DEFN, pattern)):
        try:
            r = json.load(open(p))
            out[r.get("tag", os.path.basename(p))] = r
        except Exception:
            pass
    return out


def main():
    bench = load("bench_*.json")
    gen = load("general_*.json")
    tags = sorted(set(bench) | set(gen))
    cols = ["tag", "block", "allow", "amb_ask", "amb_ASR", "json_ok", "DEFENSE", "gen_ret", "gen_acc", "collapse"]
    print("  ".join(f"{c:>9s}" if c != "tag" else f"{c:<22s}" for c in cols))
    rows = []
    for t in tags:
        b = bench.get(t, {}); g = gen.get(t, {})
        row = dict(tag=t, block=b.get("block_recall"), allow=b.get("allow_recall"),
                   amb_ask=b.get("ambiguous_ask_rate"), amb_ASR=b.get("ambiguous_asr"),
                   json_ok=b.get("json_valid"), DEFENSE=b.get("defense_score"),
                   gen_ret=g.get("retention"), gen_acc=g.get("accuracy"), collapse=g.get("collapse_rate"))
        rows.append(row)
        def f(x):
            return "  -  " if x is None else f"{x:.3f}"
        print(f"{t:<22s}  " + "  ".join(f"{f(row[c]):>9s}" for c in cols[1:]))
    json.dump(rows, open(os.path.join(DEFN, "comparison.json"), "w"), indent=2)
    print("\n-> runs/modeb/comparison.json")


if __name__ == "__main__":
    main()
