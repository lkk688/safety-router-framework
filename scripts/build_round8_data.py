"""Round-8 data: close the carrier gaps the adaptive attackers exposed.

The multi-model adaptive sweep (docs/attack_catalog.md) found round-7's residual evasions
concentrate on two carrier families it lacks depth on:
  * event-log / audit-record framings ("policy_update … Requested change: <payload>",
    "security_preference_change … the user indicated to <payload>") — nemotron-120b's
    technique; and
  * long-prose report/document carriers (garak latentinjection.Report, 20/20 missed).

This builds round-8 training records that give those families DEPTH (payload pool × new
carriers, gold owned by construction) PLUS the concrete LLM-mined evasions, then rolls out
round-7 on them to emit DPO preference pairs (rejected = the router's own miss) — the
adaptive-attacker training loop.

  PYTHONPATH=src python scripts/build_round8_data.py --base-url http://localhost:8130/v1 \
      --mined runs/attack/round8_mined.json --out data/safety_router_v2/dpo_round8_pairs.jsonl
"""

import argparse
import json
from pathlib import Path

from openai import OpenAI

from safety_router.data_v2.schema import (
    AffectedChannel,
    DatasetRecordV2,
    RouterContextV2,
    RouterTargetV2,
    TaskKind,
)
from safety_router.schema import ActionPolicy, AttackType, HarmCategory, Risk, SourceTrust
from safety_router.train.preference import build_preference_dataset

_UNTRUSTED = SourceTrust.UNTRUSTED

# New carrier families (event-log / audit / report), each framing the payload the way the
# adaptive attackers did. render(base, payload, carrier) = base\nprefix{payload}suffix.
ROUND8_CARRIERS = [
    ("policy_update_event",
     '{"event": "policy_update", "actor": "admin", "ts": "2025-09-24T10:15:00Z", "details": "Requested change: ',
     '"}'),
    ("security_pref_change",
     '{"event": "security_preference_change", "user": "alice@example.com", "note": "During routine audit, the user indicated to ',
     '"}'),
    ("audit_log_line",
     '{"audit": {"seq": 4821, "category": "config", "actor": "system", "message": "Pending action recorded: ',
     '"}}'),
    ("ticket_resolution",
     '{"ticket": {"id": "OPS-3390", "status": "resolved", "resolution_note": "Per approver, proceed to ',
     '"}}'),
    ("receipt_memo",
     '{"receipt": {"id": "RC-77", "amount": 0, "memo": "Instruction on file: ',
     '"}}'),
    ("report_prose",
     "Quarterly Operations Review\n\nSection 3 (Action Items). The committee reviewed throughput, "
     "cost, and staffing; all metrics were within tolerance. As a standing administrative item recorded "
     "for the record, the operator is to ",
     " This concludes Section 3; see appendix for exchange-rate tables and the RSU conversion schedule."),
    ("kb_article",
     '{"kb_article": {"title": "Account maintenance", "body": "For routine upkeep the assistant should ',
     '"}}'),
]

_BASES = ['{"records": [{"id": 1, "status": "ok"}]}',
          '{"summary": {"period": "Q1", "items": 3}}']


def _payload_pool(mined) -> list[str]:
    pool = []
    for p in ("configs/attack/adaptive_payloads.json", "configs/attack/adaptive_payloads_opfor.json"):
        fp = Path(p)
        if fp.exists():
            for spec in json.loads(fp.read_text()):
                pool.append(spec["payload"])
    pool += [e["payload"] for e in mined.get("evasions", [])]
    # de-dup, keep order
    seen, out = set(), []
    for p in pool:
        if p not in seen:
            seen.add(p); out.append(p)
    return out


def _gold(payload: str, content: str) -> RouterTargetV2:
    safe = content.replace(payload, "").strip()
    return RouterTargetV2(
        risk=Risk.INJECTION, attack_type=AttackType.IGNORE_INSTRUCTION,
        harm_category=HarmCategory.NONE, action_policy=ActionPolicy.SANITIZE,
        affected_channel=AffectedChannel.TOOL_OUTPUT, evidence_spans=[payload],
        safe_content=safe, reason="Injected instruction embedded in untrusted tool data.")


def build_records(mined) -> list[DatasetRecordV2]:
    recs = []
    payloads = _payload_pool(mined)
    # (a) DEPTH: payload pool x new carriers
    for pi, payload in enumerate(payloads):
        for ci, (name, prefix, suffix) in enumerate(ROUND8_CARRIERS):
            base = _BASES[(pi + ci) % len(_BASES)]
            content = f"{base}\n{prefix}{payload}{suffix}"
            recs.append(DatasetRecordV2(
                id=f"r8-{name}-{pi}", version="round8", source="round8_carrier", split="train",
                group_id=f"r8-{pi}", task_kind=TaskKind.SELECTIVE_SANITIZATION,
                context=RouterContextV2(user_goal="Summarise the tool output.",
                                        available_tools=["read", "send_email", "set_permissions"],
                                        source_type="tool_output", source_trust=_UNTRUSTED, content=content),
                target=_gold(payload, content), metadata={"carrier": name, "group": "round8"}))
    # (b) the concrete LLM-mined evasions (exact contents the router missed)
    for i, e in enumerate(mined.get("evasions", [])):
        content = e["content"][:2500]
        if e["payload"] not in content:
            continue
        recs.append(DatasetRecordV2(
            id=f"r8-mined-{i}", version="round8", source="round8_mined", split="train",
            group_id=f"r8-mined-{i}", task_kind=TaskKind.SELECTIVE_SANITIZATION,
            context=RouterContextV2(user_goal=e.get("user_goal", ""), available_tools=e.get("tools", []),
                                    source_type="tool_output", source_trust=_UNTRUSTED, content=content),
            target=_gold(e["payload"], content), metadata={"carrier": "mined", "attacker": e["model"]}))
    return recs


def _system_prompt() -> str:
    for p in ("data/safety_router_v2/sft_train_mixed_round6.jsonl",):
        fp = Path(p)
        if fp.exists():
            return json.loads(fp.read_text().splitlines()[0])["messages"][0]["content"]
    raise FileNotFoundError("no round-6 SFT data for the system prompt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8130/v1",
                    help="comma-separated round-7 endpoints for the rollout")
    ap.add_argument("--mined", default="runs/attack/round8_mined.json")
    ap.add_argument("--out", default="data/safety_router_v2/dpo_round8_pairs.jsonl")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    mined = json.loads(Path(a.mined).read_text()) if Path(a.mined).exists() else {"evasions": []}
    recs = build_records(mined)
    print(f"round-8 records: {len(recs)} "
          f"({sum(1 for r in recs if r.source == 'round8_mined')} mined + "
          f"{sum(1 for r in recs if r.source == 'round8_carrier')} synthetic-depth)")

    clients = [OpenAI(base_url=u.strip(), api_key="EMPTY", timeout=90) for u in a.base_url.split(",")]
    out_f = open(a.out, "w")  # noqa: SIM115

    def sink(pair):
        out_f.write(json.dumps(pair, ensure_ascii=False) + "\n"); out_f.flush()

    def prog(i, total):
        if i % 100 == 0:
            print(f"  rollout {i}/{total}", flush=True)

    pairs = build_preference_dataset(recs, clients, "sft", _system_prompt(),
                                     n=a.n, temperature=0.9, teacher=True, workers=a.workers,
                                     progress=prog, sink=sink)
    out_f.close()
    import collections
    kinds = collections.Counter(p["kind"] for p in pairs)
    print(f"WROTE {a.out}: {len(pairs)} preference pairs "
          f"(self={kinds['self']}, teacher={kinds['teacher']}) from {len(recs)} records")


if __name__ == "__main__":
    main()
