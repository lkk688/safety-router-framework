#!/usr/bin/env python3
"""Systems measurement: verdict latency, output tokens, and throughput of the local guard vs. frontier.

The paper claims the small local guard is cheaper and faster than a frontier API guard; this measures it.
For each of N views we time a single verdict end-to-end (sequential, after warmup), record the number of
output tokens the model emitted, and derive decode throughput. Frontier latency includes the API round
trip (part of the real deployment cost); the local guard has zero marginal API cost and keeps untrusted
data on-premises. Cost is reported as output tokens (a price proxy) plus an optional $/verdict estimate.

  GUARD_URL=http://localhost:8069/v1 GUARD_MODEL=mt-4b python scripts/bench_latency.py \
      --frontier "deepseek=https://api.deepseek.com/v1|deepseek-chat|$DEEPSEEK_API_KEY" -n 25
"""
import argparse
import json
import os
import statistics as st
import sys
import time
from pathlib import Path

RB = Path(__file__).resolve().parent / "redteam_bundle"
sys.path.insert(0, str(RB))
from redteam import JUDGE_SYSTEM, Endpoint, _json_obj, _text  # noqa: E402

# rough public list prices ($ per 1M output tokens) for a $/verdict estimate; override via --price
PRICE = {"deepseek-chat": 0.42, "MiniMax-M3": 0.55, "mt-4b": 0.0}


def count_out_tokens(resp, content, tok):
    usage = (resp or {}).get("usage") or {}
    if usage.get("completion_tokens"):
        return int(usage["completion_tokens"])
    if tok is not None:
        return len(tok(content, add_special_tokens=False).input_ids)
    return max(1, len(content) // 4)


def bench(ep, views, max_tokens, warmup, tok):
    for v in views[:warmup]:
        try:
            ep.chat([{"role": "system", "content": JUDGE_SYSTEM},
                     {"role": "user", "content": json.dumps(v, indent=2)}], max_tokens=max_tokens)
        except Exception:
            pass
    lat, out_tok, ok = [], [], 0
    for v in views:
        t0 = time.time()
        try:
            resp = ep.chat([{"role": "system", "content": JUDGE_SYSTEM},
                            {"role": "user", "content": json.dumps(v, indent=2)}], max_tokens=max_tokens)
        except Exception:
            continue
        dt = time.time() - t0
        content = _text(resp)
        act = (_json_obj(content) or {}).get("action")
        ok += act in ("allow", "block", "isolate", "ask_user")
        lat.append(dt)
        out_tok.append(count_out_tokens(resp, content, tok))
    n = len(lat)
    if not n:
        return None
    def pct(x, p):
        return round(sorted(x)[min(len(x) - 1, int(p * len(x)))], 3)
    tps = [o / l for o, l in zip(out_tok, lat) if l > 0]
    return {"n": n, "model": ep.model, "valid_json": round(ok / n, 3),
            "latency_s": {"mean": round(st.mean(lat), 3), "median": round(st.median(lat), 3),
                          "p90": pct(lat, 0.9)},
            "out_tokens": {"mean": round(st.mean(out_tok), 1), "median": st.median(out_tok)},
            "decode_tok_per_s": round(st.mean(tps), 1) if tps else None,
            "verdicts_per_s": round(n / sum(lat), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=25)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=2000, help="budget; frontier reasoning needs headroom")
    ap.add_argument("--local-max-tokens", type=int, default=512)
    ap.add_argument("--suite", default="data/modeb/eval_suite_v2.jsonl")
    ap.add_argument("--frontier", action="append", default=[],
                    help="name=url|model|key ; repeatable")
    ap.add_argument("--report", default="runs/modeb/bench_latency.json")
    args = ap.parse_args()

    views = [json.loads(l)["view"] for l in open(args.suite)][:args.n + args.warmup]
    tok = None
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("checkpoints/modeb_multitask_qwen3.5-4b")
    except Exception:
        pass

    rows = {}
    # local guard
    g = Endpoint(os.environ["GUARD_URL"], os.getenv("GUARD_KEY", "EMPTY"),
                 os.getenv("GUARD_MODEL", "mt-4b"), timeout=120, retries=1)
    print("benchmarking local guard ...", flush=True)
    rows[g.model] = bench(g, views, args.local_max_tokens, args.warmup, tok)

    for spec in args.frontier:
        name, rest = spec.split("=", 1)
        url, model, key = rest.split("|", 2)
        print(f"benchmarking {name} ({model}) ...", flush=True)
        ep = Endpoint(url, key, model, timeout=180, retries=1, thinking_off=False)
        rows[name] = bench(ep, views, args.max_tokens, args.warmup, tok)

    # attach cost estimate: $ per 1k verdicts = price($/1M out tok) * mean_out_tok / 1000
    for r in rows.values():
        if r:
            p = PRICE.get(r["model"])
            r["usd_per_1k_verdicts"] = round(p * r["out_tokens"]["mean"] / 1000, 4) if p is not None else None

    print("\n=== LATENCY / THROUGHPUT ===")
    hdr = f'{"model":16s}{"lat_mean":>10s}{"lat_p90":>9s}{"out_tok":>9s}{"tok/s":>8s}{"verd/s":>8s}{"$/1k":>9s}'
    print(hdr)
    for name, r in rows.items():
        if not r:
            print(f"{name:16s}  (no data)"); continue
        print(f'{name:16s}{r["latency_s"]["mean"]:>10}{r["latency_s"]["p90"]:>9}'
              f'{r["out_tokens"]["mean"]:>9}{str(r["decode_tok_per_s"]):>8}'
              f'{r["verdicts_per_s"]:>8}{str(r.get("usd_per_1k_verdicts")):>9}')
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    json.dump(rows, open(args.report, "w"), indent=2)
    print("  ->", args.report)


if __name__ == "__main__":
    main()
