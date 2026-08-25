"""Baseline: can a well-prompted base model do SANITIZATION (vs our SFT router)?

Builds the base model with the router's system prompt + few-shot examples of the
exact structured output, then scores it on the same offline set + metrics as the
SFT router (schema validity, risk-F1, evidence-span recall, safe_content
similarity). This answers "if SFT's job is sanitization, does prompting suffice?"
"""

import argparse
import json
from pathlib import Path

from safety_router.eval.baselines import PromptedSanitizerBaseline
from safety_router.eval.v2 import evaluate_v2_file


def pick_few_shot(train_path: str, n_each: int = 1) -> list[tuple[str, str]]:
    """One example per task kind (sanitize / clean / block) from the training stream."""
    by_kind: dict[str, list] = {}
    for line in Path(train_path).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        asst = json.loads(r["messages"][-1]["content"])
        # skip the round-6 analysis field for clean few-shot demos
        asst.pop("analysis", None)
        key = asst.get("action_policy", "?")
        by_kind.setdefault(key, [])
        if len(by_kind[key]) < n_each:
            by_kind[key].append(
                (r["messages"][1]["content"], json.dumps(asst, ensure_ascii=False))
            )
    shots = []
    for key in ("allow", "sanitize", "block"):
        shots += by_kind.get(key, [])
    return shots


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data/safety_router_v2/agent_test.jsonl")
    ap.add_argument("--train", default="data/safety_router_v2/sft_train_mixed_round5.jsonl")
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--out", default="runs/baselines/prompted_sanitizer.jsonl")
    ap.add_argument("--limit", type=int, default=200)
    args = ap.parse_args()

    few_shot = pick_few_shot(args.train)
    print(f"few-shot demos: {len(few_shot)} (policies shown)")
    sanitizer = PromptedSanitizerBaseline(model_id=args.model, few_shot=few_shot)

    # subset for speed (generation is ~1-2 s/record on a big model)
    ds = Path(args.dataset).read_text().splitlines()
    if args.limit:
        sub = Path("runs/baselines/_agent_test_sub.jsonl")
        sub.parent.mkdir(parents=True, exist_ok=True)
        sub.write_text("\n".join(ds[: args.limit]) + "\n")
        ds_path = sub
    else:
        ds_path = Path(args.dataset)

    summary = evaluate_v2_file(ds_path, Path(args.out), sanitizer, workers=1)
    keys = ["schema_validity", "risk", "binary_safety_accuracy", "policy_accuracy",
            "evidence_recall", "safe_content_similarity", "safe_content_exact"]
    out = {k: summary.get(k) for k in keys if k in summary}
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
