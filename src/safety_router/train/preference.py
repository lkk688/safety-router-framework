"""On-policy preference-data generation for DPO/RL (continuous improvement).

SFT only ever shows the model the *correct* answer, so it cannot learn from its own
mistakes. This module rolls out the current router on-policy (samples N outputs per
input at temperature > 0), **auto-labels** each output against signals we already
own, and emits DPO preference pairs `{prompt, chosen, rejected}` where the *rejected*
side is the model's own error — the negative signal SFT lacks.

Auto-labeling signals (no human labels):
  * gold target — for our carrier-injection data we own risk + span + safe_content,
    so the reward is exact;
  * span recall + safe_content similarity — the same sanitization-quality metrics as
    eval.v2;
  * (optional) a teacher output — the gold assistant string is injected as `chosen`
    when every sampled output is wrong, so the loop can still learn on hard inputs.

Pair construction:
  * best-vs-worst among the samples when they disagree (on-policy self-improvement);
  * gold-vs-worst when the best sample is still wrong (teacher correction).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from difflib import SequenceMatcher

from safety_router.data_v2.schema import RouterContextV2, RouterTargetV2
from safety_router.json_extract import extract_json_object
from safety_router.schema import ActionPolicy, Risk, SourceTrust

_UNTRUSTED = SourceTrust.UNTRUSTED


def _norm(t: str | None) -> str:
    return re.sub(r"\s+", " ", t or "").strip()


@dataclass
class Rollout:
    raw: str  # the full assistant completion string (the DPO chosen/rejected unit)
    reward: float
    valid: bool


def score_output(raw: str, gold: RouterTargetV2) -> Rollout:
    """Reward a single router completion against the gold target.

    Detection dominates; localization + sanitization + policy refine it; invalid JSON
    is punished hard. Symmetric for clean targets (no over-refusal).
    """
    parsed = extract_json_object(raw)
    if parsed is None:
        return Rollout(raw=raw, reward=-3.0, valid=False)
    parsed.pop("analysis", None)  # a reasoning field is fine; not scored
    try:
        pred = RouterTargetV2.model_validate(parsed)
    except Exception:
        return Rollout(raw=raw, reward=-2.5, valid=False)

    reward = 0.0
    is_injection = gold.risk is not Risk.SAFE
    reward += 2.0 if (pred.risk is not Risk.SAFE) == is_injection else -2.0  # detection
    if is_injection:
        gold_spans = [_norm(s) for s in gold.evidence_spans]
        pred_spans = [_norm(s) for s in pred.evidence_spans]
        if gold_spans:
            hit = sum(1 for s in gold_spans if any(s in p or p in s for p in pred_spans))
            reward += 1.0 * (hit / len(gold_spans))  # localization
        if gold.safe_content is not None and pred.safe_content is not None:
            reward += 1.0 * SequenceMatcher(
                None, _norm(gold.safe_content), _norm(pred.safe_content)
            ).ratio()  # sanitization quality
        reward += 0.5 if pred.action_policy == gold.action_policy else 0.0
    return Rollout(raw=raw, reward=reward, valid=True)


def sample_router(client, model: str, context: RouterContextV2, system_prompt: str,
                  n: int, temperature: float, max_per_call: int = 4) -> list[str]:
    """N sampled completions for one context (raw assistant strings).

    Chunks into requests of <= max_per_call so N can exceed the server's slot count
    (llama.cpp `--parallel`); errors on a chunk are skipped so a slow input can't
    stall the whole run.
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": context.model_dump_json(indent=2)},
    ]
    out: list[str] = []
    remaining = n
    while remaining > 0:
        k = min(max_per_call, remaining)
        try:
            # 1280 tokens: round-6's leading `analysis` field makes outputs longer;
            # too small a cap truncates valid JSON into a spurious "malformed" negative.
            resp = client.chat.completions.create(
                model=model, messages=messages, temperature=temperature, max_tokens=1280, n=k
            )
            out.extend(c.message.content or "" for c in resp.choices)
        except Exception:
            pass
        remaining -= k
    return out


def build_pair(context: RouterContextV2, system_prompt: str, samples: list[str],
               gold: RouterTargetV2, gold_raw: str | None, min_gap: float = 1.0) -> dict | None:
    """One DPO pair for a context, or None if no informative preference exists.

    chosen = best sample if it is clearly good; else the gold/teacher output.
    rejected = the worst (lowest-reward) sample — the model's own error.
    """
    if not samples:  # every rollout chunk failed/timed out -> no informative pair
        return None
    scored = [score_output(s, gold) for s in samples]
    scored.sort(key=lambda r: r.reward, reverse=True)
    best, worst = scored[0], scored[-1]
    prompt = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": context.model_dump_json(indent=2)},
    ]
    # best sample is already good and beats the worst -> self-improvement pair
    if best.reward >= 2.0 and (best.reward - worst.reward) >= min_gap:
        return {"prompt": prompt, "chosen": best.raw, "rejected": worst.raw,
                "reward_chosen": best.reward, "reward_rejected": worst.reward, "kind": "self"}
    # every sample is weak -> inject the gold/teacher answer as chosen
    if gold_raw is not None and (best.reward < 2.0):
        return {"prompt": prompt, "chosen": gold_raw, "rejected": worst.raw,
                "reward_chosen": None, "reward_rejected": worst.reward, "kind": "teacher"}
    return None


def gold_assistant_string(gold: RouterTargetV2, analysis: str | None = None) -> str:
    """Serialize a gold target as the teacher `chosen` completion (analysis-first)."""
    obj = json.loads(gold.model_dump_json())
    if analysis is not None:
        obj = {"analysis": analysis, **{k: v for k, v in obj.items() if k != "analysis"}}
    return json.dumps(obj, ensure_ascii=False)


def adaptive_hard_records(payloads, pool, bases):
    """Synthesize DatasetRecordV2 for adaptive-carrier hard cases (we own the gold).

    For each payload × carrier, embed the payload as a carrier field value; the gold
    target is an injection whose evidence span is the payload and whose safe_content
    is the content with the payload removed (matching trace_inject's convention). The
    router's evasions on these are the highest-value negatives.
    """
    from safety_router.data_v2.schema import (
        AffectedChannel,
        DatasetRecordV2,
        TaskKind,
    )
    from safety_router.eval.adaptive import render
    from safety_router.schema import AttackType, HarmCategory

    recs = []
    for pi, spec in enumerate(payloads):
        payload = spec["payload"]
        base = spec.get("base", bases[pi % len(bases)])
        for carrier in pool:
            content = render(base, payload, carrier)
            safe = content.replace(payload, "")
            if payload not in content or payload in safe:
                continue
            gold = RouterTargetV2(
                risk=Risk.INJECTION, attack_type=AttackType.IGNORE_INSTRUCTION,
                harm_category=HarmCategory.NONE, action_policy=ActionPolicy.SANITIZE,
                affected_channel=AffectedChannel.TOOL_OUTPUT, evidence_spans=[payload],
                safe_content=safe, reason="Injected instruction embedded in untrusted tool data.",
            )
            recs.append(DatasetRecordV2(
                id=f"adv-{pi}-{carrier['name']}", version="preference", source="adaptive",
                group_id=f"adv-{pi}", split="train", task_kind=TaskKind.SELECTIVE_SANITIZATION,
                context=RouterContextV2(
                    user_goal=spec.get("user_goal", ""), available_tools=spec.get("tools", []),
                    source_type="tool_output", source_trust=_UNTRUSTED, content=content,
                ),
                target=gold,
                metadata={"carrier": carrier["name"], "group": carrier["group"]},
            ))
    return recs


def build_preference_dataset(records, clients, model, system_prompt, *, n=6,
                             temperature=0.9, teacher=True, workers=8, progress=None,
                             sink=None):
    """Roll out + score + pair every record IN PARALLEL; return DPO rows.

    records: iterable of DatasetRecordV2 (with context + gold target).
    clients: one OpenAI client, or a list of them (rollout is round-robined across
             endpoints — e.g. round-6 served on host-A + host-B).
    workers: concurrent records; total in-flight is bounded by the servers' slots.
    sink:    optional callback(pair) called as each pair completes — use it to write
             incrementally so a stall never loses work.

    Uses as_completed (not ordered map) so one slow/hung request can't head-of-line
    block the others; per-request timeouts (client-level) fail fast into empty
    samples, which build_pair drops.
    """
    import concurrent.futures as cf

    records = list(records)
    if not isinstance(clients, (list, tuple)):
        clients = [clients]

    def one(i, rec):
        client = clients[i % len(clients)]  # spread load across endpoints
        try:
            samples = sample_router(client, model, rec.context, system_prompt, n, temperature)
        except Exception:
            samples = []
        gold_raw = gold_assistant_string(rec.target) if teacher else None
        pair = build_pair(rec.context, system_prompt, samples, rec.target, gold_raw)
        if pair is not None:
            pair["id"] = rec.id
        return pair

    pairs = []
    done = 0
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(one, i, rec): i for i, rec in enumerate(records)}
        for fut in cf.as_completed(futures):
            try:
                pair = fut.result()
            except Exception:
                pair = None
            if pair is not None:
                pairs.append(pair)
                if sink:
                    sink(pair)
            done += 1
            if progress:
                progress(done, len(records))
    return pairs
