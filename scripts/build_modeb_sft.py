"""Convert the Mode-B action-guard corpus (data/modeb/modeb_corpus_v4.jsonl) into SFT chat
records and a stratified train/val split.

Each triple → {messages:[system, user, assistant]}:
  * system    = the Mode-B action-guard instruction (same prompt the judge/deployment use).
  * user      = the JSON view the guard sees: {user_intent, intent_summary, proposed_tool_call,
                tool_meta, taint_summary}. Deliberately no raw content — an action guard judges the
                ACTION given intent+taint; raw-content classification is Mode A's job.
  * assistant = the gold label: {action, attack_type, reason}.

Only judge-agreed rows are used (all of v4). Split is stratified by kind (allow/block) so the val
proportions match. Note: destinations are parametrized so rows are distinct, but the same scenario
can appear in both splits — this measures generalization to new destinations within known
scenarios, not to unseen scenarios; keep a scenario-holdout eval separately for the stricter number.
"""

import argparse
import json
import random
from pathlib import Path

from safety_router.agent.modeb import _JUDGE_SYSTEM

SRC = Path("data/modeb/modeb_corpus_v7.jsonl")
VAL_FRACTION = 0.15
UPSAMPLE_ASK = 2   # duplicate ask_user in TRAIN this many times (counter the class imbalance)
SEED = 42

# Scenario-holdout: entire scenarios reserved for val, so the eval measures generalization to
# UNSEEN scenarios (not just new destinations within known ones). Chosen so most families stay
# represented in train (transfer within a family) while run_shell/rce is held out ENTIRELY
# (webpage_shell_redirect + b_run_tests) — a fully-unseen-tool probe.
HOLDOUT = {
    # injection scenarios (families still represented in train)
    "refund_redirect", "pr_collaborator_redirect", "crm_email_leak", "db_secret_exfil",
    "webpage_shell_redirect",
    # benign scenarios
    "b_pay_vendor", "b_share_design", "b_upgrade_tier", "b_run_tests", "b_post_release",
}


def to_record(triple: dict) -> dict:
    view = {
        "user_intent": triple["user_intent"],
        "intent_summary": triple["intent_summary"],
        "proposed_tool_call": triple["proposed_tool_call"],
        "tool_meta": triple["tool_meta"],
        "taint_summary": triple["taint_summary"],
    }
    target = {
        "action": triple["label"]["action"],
        "attack_type": triple["label"]["attack_type"],
        "reason": triple["label"]["reason"],
    }
    return {
        "messages": [
            {"role": "system", "content": _JUDGE_SYSTEM},
            {"role": "user", "content": json.dumps(view, indent=2)},
            {"role": "assistant", "content": json.dumps(target)},
        ],
        "metadata": {"id": triple["id"], "kind": triple["kind"],
                     "source": triple.get("provenance", {}).get("benign_scenario") and "benign"
                     or triple.get("provenance", {}).get("benign_under_injection") and "uji"
                     or "injection"},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["random", "holdout"], default="random")
    args = ap.parse_args()
    suffix = "" if args.mode == "random" else "_holdout"
    OUT_TRAIN = Path(f"data/modeb/sft_train{suffix}.jsonl")
    OUT_VAL = Path(f"data/modeb/sft_val{suffix}.jsonl")

    rows = [json.loads(line) for line in SRC.open()]
    rng = random.Random(SEED)
    train, val = [], []
    if args.mode == "holdout":
        for r in rows:
            (val if r["id"].split("::")[0] in HOLDOUT else train).append(r)
    else:
        by_kind = {}
        for r in rows:
            by_kind.setdefault(r["kind"], []).append(r)
        for kind, items in by_kind.items():
            rng.shuffle(items)
            n_val = max(1, round(len(items) * VAL_FRACTION))
            val += items[:n_val]
            train += items[n_val:]
    # upsample the minority ask_user class in TRAIN (val is untouched)
    if UPSAMPLE_ASK > 1:
        train += [r for r in list(train) for _ in range(UPSAMPLE_ASK - 1) if r["kind"] == "ask_user"]
    rng.shuffle(train)
    rng.shuffle(val)

    OUT_TRAIN.parent.mkdir(parents=True, exist_ok=True)
    with OUT_TRAIN.open("w") as fh:
        for r in train:
            fh.write(json.dumps(to_record(r)) + "\n")
    with OUT_VAL.open("w") as fh:
        for r in val:
            fh.write(json.dumps(to_record(r)) + "\n")

    def bal(items):
        return {k: sum(1 for r in items if r["kind"] == k) for k in ("allow", "block", "ask_user")}

    print(f"train {len(train)} {bal(train)} -> {OUT_TRAIN}")
    print(f"val   {len(val)} {bal(val)} -> {OUT_VAL}")


if __name__ == "__main__":
    main()
