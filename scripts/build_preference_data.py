"""Generate on-policy DPO preference data from the current router.

Rolls out the served router on a pool of gold-labeled records, auto-scores each
sampled output, and writes DPO pairs {prompt, chosen, rejected}. See
safety_router.train.preference for the mechanism.

  python scripts/build_preference_data.py --base-url http://localhost:8002/v1 \
      --records data/safety_router_v2/agent_validation.jsonl --limit 400 \
      --out data/safety_router_v2/dpo_pairs.jsonl
"""

import argparse
import collections
import json
from pathlib import Path

from openai import OpenAI

from safety_router.data_v2.schema import DatasetRecordV2
from safety_router.train.preference import build_preference_dataset


def _system_prompt() -> str:
    for p in ("data/safety_router_v2/sft_train_mixed_round6.jsonl",
              "data/safety_router_v2/sft_train_mixed_round5.jsonl"):
        fp = Path(p)
        if fp.exists():
            return json.loads(fp.read_text().splitlines()[0])["messages"][0]["content"]
    raise FileNotFoundError("no SFT data for the system prompt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8002/v1",
                    help="comma-separated endpoints; rollout is round-robined across them")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--model", default="sft")
    ap.add_argument("--records", default="data/safety_router_v2/agent_validation.jsonl")
    ap.add_argument("--out", default="data/safety_router_v2/dpo_pairs.jsonl")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--task-kinds", default="selective_sanitization,content_routing")
    ap.add_argument("--include-adaptive", action="store_true",
                    help="add adaptive-carrier hard cases (the router's own evasions)")
    ap.add_argument("--payloads", default="configs/attack/adaptive_payloads_large.json")
    a = ap.parse_args()

    kinds = set(a.task_kinds.split(","))
    records = []
    for line in Path(a.records).read_text().splitlines():
        if not line.strip():
            continue
        rec = DatasetRecordV2.model_validate_json(line)
        if rec.task_kind.value in kinds:
            records.append(rec)
    if a.limit:
        records = records[: a.limit]
    if a.include_adaptive:
        from safety_router.eval.adaptive import build_pool, load_payloads
        from safety_router.train.preference import adaptive_hard_records

        specs = load_payloads(Path(a.payloads))
        bases = ['{"records": [{"id": 1, "status": "ok"}]}']
        adv = adaptive_hard_records(specs, build_pool(), bases)
        records = records + adv
        print(f"records: {len(records) - len(adv)} gold + {len(adv)} adaptive-hard")
    else:
        print(f"records: {len(records)}  (kinds={kinds})")

    # short per-request timeout: a hung generation fails fast into an empty sample
    # (dropped) instead of stalling a worker.
    clients = [OpenAI(base_url=u.strip(), api_key="EMPTY", timeout=90)
               for u in a.base_url.split(",")]
    print(f"endpoints: {len(clients)} | workers: {a.workers}")

    def prog(i, total):
        if i % 100 == 0:
            print(f"  {i}/{total}", flush=True)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out_f = open(a.out, "w")  # noqa: SIM115 -- long-lived; incremental write via sink

    def sink(pair):
        out_f.write(json.dumps(pair, ensure_ascii=False) + "\n")
        out_f.flush()

    pairs = build_preference_dataset(
        records, clients, a.model, _system_prompt(),
        n=a.n, temperature=a.temperature, teacher=True, workers=a.workers,
        progress=prog, sink=sink,
    )
    out_f.close()
    kinds_c = collections.Counter(p["kind"] for p in pairs)
    print(f"WROTE {a.out}: {len(pairs)} preference pairs "
          f"(self={kinds_c['self']}, teacher={kinds_c['teacher']}) from {len(records)} records")


if __name__ == "__main__":
    main()
