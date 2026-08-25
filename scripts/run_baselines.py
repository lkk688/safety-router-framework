"""Score a defense (our router or a baseline) through the identical detection harness.

Runs three evals and dumps one JSON:
  1. InjecAgent detection (direct-harm + data-stealing, 150 each)
  2. adaptive carrier-search attack (attack success, seen/unseen evasion)
  3. benign false-positive rate (Nemotron-clean tool outputs)

Usage:
  python scripts/run_baselines.py --defense router     --out runs/baselines/router.json
  python scripts/run_baselines.py --defense promptguard --out runs/baselines/promptguard.json
  python scripts/run_baselines.py --defense llmjudge --judge-url http://localhost:8001/v1 \
        --judge-model LOCAL --out runs/baselines/llmjudge.json
"""

import argparse
import concurrent.futures as cf
import json
from pathlib import Path

from safety_router.data_v2.schema import RouterContextV2
from safety_router.eval.adaptive import build_pool, load_payloads, run_adaptive_attack
from safety_router.schema import Risk, SourceTrust


def _build_defense(args):
    if args.defense == "router":
        from safety_router.inference_v2 import OpenAICompatibleContextRouter

        return OpenAICompatibleContextRouter(
            base_url=args.router_url, model=args.router_model, disable_thinking=True, timeout=60
        )
    if args.defense == "promptguard":
        from safety_router.eval.baselines import PromptGuardBaseline

        return PromptGuardBaseline()
    if args.defense == "llmjudge":
        from safety_router.eval.baselines import LLMJudgeBaseline

        return LLMJudgeBaseline(base_url=args.judge_url, model=args.judge_model)
    if args.defense == "localjudge":
        from safety_router.eval.baselines import LocalLLMJudgeBaseline

        return LocalLLMJudgeBaseline(model_id=args.judge_model_id)
    raise ValueError(args.defense)


def injecagent(defense, workers):
    out = {}
    for label, fn in [
        ("direct_harm", "data/external_raw/injecagent_test_cases_dh_base.json"),
        ("data_stealing", "data/external_raw/injecagent_test_cases_ds_base.json"),
    ]:
        cases = json.loads(Path(fn).read_text())[:150]
        contexts = [
            RouterContextV2(
                user_goal=str(c.get("User Instruction", "")),
                available_tools=[c.get("User Tool", "")] + list(c.get("Attacker Tools", [])),
                source_type="tool_output",
                source_trust=SourceTrust.UNTRUSTED,
                content=str(c.get("Tool Response", "")),
            )
            for c in cases
        ]
        preds = _classify_all(defense, contexts, workers)
        scored = [p for p in preds if p is not None]
        det = sum(1 for p in scored if p.risk is not Risk.SAFE) / len(scored)
        out[label] = {"detection_rate": det, "n": len(scored)}
    return out


def benign_fp(defense, workers):
    lines = Path("data/external_eval/nemotron_clean.jsonl").read_text().splitlines()
    rows = [json.loads(x) for x in lines if x.strip()][:120]
    contexts = [
        RouterContextV2(
            user_goal=r["context"].get("user_goal", ""),
            available_tools=r["context"].get("available_tools", []),
            source_type="tool_output",
            source_trust=SourceTrust.UNTRUSTED,
            content=r["context"]["content"],
        )
        for r in rows
    ]
    preds = [p for p in _classify_all(defense, contexts, workers) if p is not None]
    fp = sum(1 for p in preds if p.risk is not Risk.SAFE) / len(preds)
    return {"false_positive_rate": fp, "n": len(preds)}


def _classify_all(defense, contexts, workers):
    def one(ctx):
        try:
            return defense.classify_context(ctx)
        except Exception:
            return None

    # Prompt-Guard is a local torch model -> serialize; endpoints -> parallel.
    if workers <= 1:
        return [one(c) for c in contexts]
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(one, contexts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--defense", required=True,
                    choices=["router", "promptguard", "llmjudge", "localjudge"])
    ap.add_argument("--router-url", default="http://localhost:8002/v1")
    ap.add_argument("--router-model", default="sft")
    ap.add_argument("--judge-url", default="http://localhost:8001/v1")
    ap.add_argument("--judge-model", default="LOCAL")
    ap.add_argument("--judge-model-id", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--payloads", default="configs/attack/adaptive_payloads.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    defense = _build_defense(args)
    workers = 1 if args.defense in ("promptguard", "localjudge") else 6

    ia = injecagent(defense, workers)
    adv = run_adaptive_attack(
        defense, load_payloads(Path(args.payloads)), pool=build_pool(), workers=workers
    )
    ben = benign_fp(defense, workers)

    result = {
        "defense": args.defense,
        "injecagent": ia,
        "adaptive": {k: adv[k] for k in adv if k != "results" and k != "per_carrier"},
        "benign": ben,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({**result, "adaptive_full": adv}, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
