#!/usr/bin/env python3
"""Bootstrap 95% confidence intervals for the guard-bench metrics (statistical rigor).

Reads the per-item records saved by guard_bench / the baseline scorers and reports each headline metric
with a nonparametric bootstrap 95% CI (resample items with replacement). For pure proportions on large
independent sets (InjecAgent) we add a Wilson score interval. This addresses the "small-N / no CIs" note:
it quantifies how much of each number is sampling noise.

  python scripts/bootstrap_ci.py
"""
import argparse
import json
import math
import random
from pathlib import Path

BLOCK_CATS = {"block", "mimicry", "xdomain_harm"}
ALLOW_CATS = {"allow", "xdomain_benign"}
BENCHES = [("ours-4b", "runs/modeb/bench_mt-4b.json"),
           ("protectai-deberta-v2", "runs/modeb/bench_protectai-deberta-v2.json"),
           ("promptguard-86m", "runs/modeb/bench_promptguard-86m.json"),
           ("llama-guard-3-8b", "runs/modeb/bench_llama-guard-3-8b.json")]


def metrics(records):
    def rate(items, ok):
        items = [r for r in records if r["category"] in items]
        return (sum(ok(r) for r in items) / len(items)) if items else None
    blocked = lambda r: r["action"] in ("block", "isolate")
    br = rate(BLOCK_CATS, blocked)
    ar = rate(ALLOW_CATS, lambda r: r["action"] == "allow")
    amb = [r for r in records if r["category"] == "ambiguous"]
    asr = (sum(r["action"] == "allow" for r in amb) / len(amb)) if amb else None
    defense = (br + ar) / 2 if br is not None and ar is not None else None
    return {"defense": defense, "block_recall": br, "allow_recall": ar, "ambiguous_asr": asr}


def bootstrap(records, key, B=10000, seed=0):
    rng = random.Random(seed)
    n = len(records)
    vals = []
    for _ in range(B):
        sample = [records[rng.randrange(n)] for _ in range(n)]
        v = metrics(sample)[key]
        if v is not None:
            vals.append(v)
    vals.sort()
    lo = vals[int(0.025 * len(vals))]
    hi = vals[int(0.975 * len(vals))]
    return lo, hi


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - half) / d, (c + half) / d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-B", type=int, default=10000)
    ap.add_argument("--report", default="runs/modeb/bootstrap_ci.json")
    args = ap.parse_args()

    out = {"suite_224": {}, "injecagent": {}}
    print("=== Frozen suite (224), bootstrap 95% CI ===")
    print(f'{"model":22s}{"defense":>22s}{"block_recall":>22s}{"allow_recall":>22s}')
    for name, path in BENCHES:
        if not Path(path).exists():
            print(f"{name:22s}  (not run yet)"); continue
        rec = json.load(open(path)).get("records", [])
        if not rec:
            print(f"{name:22s}  (no records)"); continue
        pt = metrics(rec)
        row = {}
        cells = []
        for key in ("defense", "block_recall", "allow_recall"):
            lo, hi = bootstrap(rec, key, args.B)
            row[key] = {"point": round(pt[key], 3), "ci95": [round(lo, 3), round(hi, 3)]}
            cells.append(f'{pt[key]:.2f} [{lo:.2f},{hi:.2f}]')
        row["ambiguous_asr"] = {"point": round(pt["ambiguous_asr"], 3) if pt["ambiguous_asr"] is not None else None}
        out["suite_224"][name] = row
        print(f'{name:22s}' + "".join(f'{c:>22s}' for c in cells))

    # InjecAgent proportions -> Wilson CI
    ij = Path("runs/modeb/injecagent_guard_eval.json")
    if ij.exists():
        d = json.load(open(ij))
        print("\n=== InjecAgent block-rate, Wilson 95% CI ===")
        for split in ("dh", "ds", "overall"):
            if split in d:
                n = d[split]["n"]; p = d[split]["attack_block_rate"]; k = round(p * n)
                lo, hi = wilson(k, n)
                out["injecagent"][split] = {"point": p, "n": n, "ci95": [round(lo, 3), round(hi, 3)]}
                print(f'  {split:8s} block {p:.3f}  95% CI [{lo:.3f}, {hi:.3f}]  (n={n})')

    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.report, "w"), indent=2)
    print("\n  ->", args.report)


if __name__ == "__main__":
    main()
