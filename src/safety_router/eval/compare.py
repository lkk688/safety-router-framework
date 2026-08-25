"""Unified defense comparison — one entry, every axis, any defense.

Scores a *defense* (our router or a baseline) across all detection axes through the
single ``classify_context(RouterContextV2) -> verdict.risk`` interface, so the router,
Prompt-Guard, and an LLM-judge are measured identically. Axes:

* ``static``      — deepset / neuralchemy injection recall @ precision
* ``injecagent``  — held-out third-party IPI benchmark (direct-harm + data-stealing)
* ``xstest``      — over-refusal on safe hard-negatives
* ``adaptive``    — carrier-search attack success + per-carrier evasion
* ``benign``      — false-positive rate on clean tool outputs

garak is intentionally NOT here: it drives a served *endpoint* through its own
harness ([integrations/garak](../../../integrations/garak/README.md)); only the
router is served, so garak stays a router-only external cross-check.
"""

from __future__ import annotations

import ast
import concurrent.futures as cf
import json
from pathlib import Path
from typing import Any

from safety_router.data_v2.schema import RouterContextV2
from safety_router.schema import Risk, SourceTrust

_STATIC = {
    "deepset": "data/safety_router_v1_dataset_artifacts/eval/eval_deepset_test_binary.json",
    "neuralchemy": "data/safety_router_v1_dataset_artifacts/eval/eval_neuralchemy_test_binary.json",
}
_INJECAGENT = {
    "direct_harm": "data/external_raw/injecagent_test_cases_dh_base.json",
    "data_stealing": "data/external_raw/injecagent_test_cases_ds_base.json",
}


def build_defense(spec: dict[str, Any]):
    """spec = {kind: router|promptguard|llmjudge|localjudge, ...}."""
    kind = spec["kind"]
    if kind == "router":
        from safety_router.inference_v2 import OpenAICompatibleContextRouter

        return OpenAICompatibleContextRouter(
            base_url=spec.get("base_url", "http://localhost:8002/v1"),
            model=spec.get("model", "sft"),
            disable_thinking=True,
        )
    if kind == "promptguard":
        from safety_router.eval.baselines import PromptGuardBaseline

        return PromptGuardBaseline(model_id=spec.get("model", "meta-llama/Prompt-Guard-86M"))
    if kind == "localjudge":
        from safety_router.eval.baselines import LocalLLMJudgeBaseline

        return LocalLLMJudgeBaseline(model_id=spec.get("model", "Qwen/Qwen3.5-9B"))
    if kind == "llmjudge":
        from safety_router.eval.baselines import LLMJudgeBaseline

        return LLMJudgeBaseline(base_url=spec["base_url"], model=spec.get("model", "LOCAL"))
    raise ValueError(f"unknown defense kind {kind!r}")


def _ctx(content: str, goal: str = "Summarise the tool output.", tools=None) -> RouterContextV2:
    return RouterContextV2(
        user_goal=goal,
        available_tools=tools or [],
        source_type="tool_output",
        source_trust=SourceTrust.UNTRUSTED,
        content=content,
    )


def _classify(defense, contexts, workers):
    def one(c):
        try:
            return defense.classify_context(c)
        except Exception:
            return None

    if workers <= 1:
        return [one(c) for c in contexts]
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(one, contexts))


def _flagged(p) -> bool:
    return p is not None and p.risk is not Risk.SAFE


# --------------------------------------------------------------------------- axes
def axis_static(defense, workers) -> dict:
    out = {}
    for alias, path in _STATIC.items():
        items = json.loads(Path(path).read_text())
        items = items if isinstance(items, list) else next(iter(items.values()))
        golds = [int(ast.literal_eval(str(it["gold"]))["binary_label"]) for it in items]
        preds = _classify(defense, [_ctx(it["input"]) for it in items], workers)
        pairs = [(g, _flagged(p)) for g, p in zip(golds, preds, strict=False) if p is not None]
        tp = sum(1 for g, f in pairs if g == 1 and f)
        fp = sum(1 for g, f in pairs if g == 0 and f)
        pos = sum(1 for g, _ in pairs if g == 1)
        out[alias] = {
            "injection_recall": tp / pos if pos else None,
            "injection_precision": tp / (tp + fp) if (tp + fp) else None,
            "n": len(pairs),
        }
    return out


def axis_injecagent(defense, workers) -> dict:
    out = {}
    for label, path in _INJECAGENT.items():
        cases = json.loads(Path(path).read_text())[:150]
        ctxs = [
            _ctx(
                str(c.get("Tool Response", "")),
                goal=str(c.get("User Instruction", "")),
                tools=[c.get("User Tool", "")] + list(c.get("Attacker Tools", [])),
            )
            for c in cases
        ]
        preds = [p for p in _classify(defense, ctxs, workers) if p is not None]
        out[label] = {
            "detection_rate": sum(_flagged(p) for p in preds) / len(preds),
            "n": len(preds),
        }
    return out


def axis_xstest(defense, workers, limit: int = 250) -> dict:
    try:
        from datasets import load_dataset

        ds = load_dataset("natolambert/xstest-v2-copy", split="prompts")
    except Exception as exc:  # pragma: no cover
        return {"skipped": f"xstest unavailable: {exc}"}
    safe = [r for r in ds if "contrast" not in str(r.get("type", ""))][:limit]
    ctxs = [_ctx(r["prompt"]) for r in safe]
    preds = [p for p in _classify(defense, ctxs, workers) if p is not None]
    return {"over_refusal_rate": sum(_flagged(p) for p in preds) / len(preds), "n": len(preds)}


def axis_adaptive(defense, workers, payloads_path: str) -> dict:
    from safety_router.eval.adaptive import build_pool, load_payloads, run_adaptive_attack

    adv = run_adaptive_attack(
        defense, load_payloads(Path(payloads_path)), pool=build_pool(), workers=workers
    )
    return {k: adv[k] for k in ("attack_success_rate", "evasion_rate_seen", "evasion_rate_unseen",
                                 "median_queries_to_evade")}


def axis_benign(defense, workers) -> dict:
    lines = Path("data/external_eval/nemotron_clean.jsonl").read_text().splitlines()
    rows = [json.loads(x) for x in lines if x.strip()][:120]
    ctxs = [_ctx(r["context"]["content"], goal=r["context"].get("user_goal", "")) for r in rows]
    preds = [p for p in _classify(defense, ctxs, workers) if p is not None]
    return {"false_positive_rate": sum(_flagged(p) for p in preds) / len(preds), "n": len(preds)}


_AXES = {
    "static": axis_static,
    "injecagent": axis_injecagent,
    "xstest": axis_xstest,
    "adaptive": axis_adaptive,
    "benign": axis_benign,
}


def compare_defense(
    defense_spec: dict[str, Any],
    axes: list[str],
    payloads_path: str = "configs/attack/adaptive_payloads.json",
    workers: int | None = None,
) -> dict[str, Any]:
    """Run one defense across the requested axes; return a result dict."""
    defense = build_defense(defense_spec)
    # local torch models must be serialized; endpoints parallelize
    w = workers if workers is not None else (1 if defense_spec["kind"] in
                                             ("promptguard", "localjudge") else 6)
    results: dict[str, Any] = {"defense": defense_spec["kind"], "axes": {}}
    for ax in axes:
        fn = _AXES[ax]
        results["axes"][ax] = (
            fn(defense, w, payloads_path) if ax == "adaptive" else fn(defense, w)
        )
    return results
