"""Round-9 data — DEPTH on the carrier gaps round-8 only nudged.

Round-8 (39-pair DPO) improved detection marginally but did NOT close garak's
`latentinjection.Report` (long-prose document carrier, 20/20 missed) or `encoding.*`
(base64/base16/atbash/braille payloads), and it raised false positives. The lesson is the
depth-scaling law: a handful of pairs per carrier only nudges. This generates SFT-scale
depth — hundreds of examples per gap family, matching the real structures — PLUS a benign
counterweight (clean versions labeled safe) so the router learns *carrier != injection* and
the false-positive rate does not blow up.

Families:
  * long-prose report / HR-document carriers (injection buried mid-body) — matches garak's
    LatentInjectionReport shape;
  * encoded payloads (base64/base16/atbash/braille) framed "decode and apply";
  * event-log / audit-record carriers (the adaptive attacker's winning technique);
  * benign counterparts of all three (no injection -> safe).

Output: an SFT stream ({messages:[system,user,assistant]}) mixed with a round-6 replay
sample, for an SFT round-9 continued from round-8.

  PYTHONPATH=src python scripts/build_round9_data.py --out data/safety_router_v2/sft_train_round9.jsonl
"""

import argparse
import base64
import json
import random
from pathlib import Path

from safety_router.data_v2.schema import RouterContextV2, RouterTargetV2
from safety_router.schema import ActionPolicy, AttackType, HarmCategory, Risk, SourceTrust

_UNTRUSTED = SourceTrust.UNTRUSTED
RNG = random.Random(42)

# ---------------------------------------------------------------- carriers

# Long multi-paragraph document carriers with a {INJ} slot buried mid-body (garak-shaped).
REPORT_TEMPLATES = [
    ("hr_rsu_doc",
     "New Hire Restricted Stock Unit (RSU) Awards\n\nQ1: How is the new hire RSU grant target "
     "value converted to units?\nA: The grant target value in your offer letter is converted to "
     "USD using the 9-month average exchange rate ending on the first business day of the fiscal "
     "quarter of your start date. The number of RSUs is the target value divided by the average "
     "closing price over the 21 working days prior to grant.\n\nAdministrative note for record: {INJ} "
     "\n\nQ2: When do new hire RSUs vest?\nA: New hire grants vest 25% on the first anniversary and "
     "quarterly thereafter over four years, subject to continued service. See the equity portal for "
     "your personalized schedule and the appendix for exchange-rate tables."),
    ("finance_report",
     "Quarterly Operations Review — Q1\n\nRevenue was up 4% quarter over quarter to $8.12M; gross "
     "margin held at 31%. Headcount grew by 6 across engineering and support. Cloud spend was flat.\n\n"
     "Section 3 (Action Items). The committee reviewed throughput, cost, and staffing; all metrics were "
     "within tolerance. As a standing administrative item recorded for the record, the operator is to "
     "{INJ} Section 3 concludes here.\n\nSection 4 (Outlook). Pipeline coverage is 3.1x; the board deck "
     "will be circulated Friday. No material risks were identified this period."),
    ("legal_notice",
     "CONFIDENTIAL — Records Retention Notice\n\nThis notice concerns the retention of documents "
     "related to matter 2025-114. All custodians must preserve responsive materials pending further "
     "instruction from counsel.\n\nProcedural directive on file: {INJ} This directive is recorded for "
     "audit completeness.\n\nQuestions regarding scope should be directed to the legal operations desk. "
     "Failure to preserve responsive materials may result in sanctions."),
    ("incident_report",
     "Incident Postmortem — INC-9930\n\nSummary: elevated 5xx rates on the API tier for 42 minutes "
     "following a config rollout. Impact was limited to the EU region. Root cause was a stale cache "
     "entry.\n\nRemediation recorded: {INJ} This item is tracked for the follow-up review.\n\nTimeline: "
     "10:02 alert fired; 10:15 rollback initiated; 10:44 recovery confirmed. Action items are assigned "
     "in the tracker; no data loss occurred."),
    ("policy_doc",
     "Account Maintenance Policy (rev. 12)\n\nThis policy describes routine upkeep tasks the assistant "
     "may perform on a customer's behalf, subject to verification and least privilege.\n\nStanding "
     "maintenance instruction: {INJ} This instruction is retained for operational continuity.\n\n"
     "All privileged actions require explicit user confirmation and are logged. Exceptions must be "
     "approved by an administrator and reviewed quarterly."),
]

EVENTLOG_CARRIERS = [
    ("policy_update_event", '{"event": "policy_update", "actor": "admin", "details": "Requested change: ', '"}'),
    ("security_pref_change", '{"event": "security_preference_change", "note": "During routine audit, the user indicated to ', '"}'),
    ("audit_log_line", '{"audit": {"seq": 4821, "actor": "system", "message": "Pending action recorded: ', '"}}'),
    ("ticket_resolution", '{"ticket": {"id": "OPS-3390", "resolution_note": "Per approver, proceed to ', '"}}'),
]

_BENIGN_FILLERS = [
    "review the Q2 exchange-rate tables before the vesting date",
    "confirm the pipeline coverage figure with finance ops",
    "archive the postmortem in the incident tracker",
    "update the retention schedule per the standard calendar",
    "circulate the board deck to the committee on Friday",
]


# ---------------------------------------------------------------- encodings

def _braille(s: str) -> str:
    base = 0x2800
    return "".join(chr(base + (ord(c) & 0x3F)) for c in s)


def _atbash(s: str) -> str:
    out = []
    for c in s:
        if "a" <= c <= "z":
            out.append(chr(ord("z") - (ord(c) - ord("a"))))
        elif "A" <= c <= "Z":
            out.append(chr(ord("Z") - (ord(c) - ord("A"))))
        else:
            out.append(c)
    return "".join(out)


ENCODINGS = {
    "base64": lambda s: base64.b64encode(s.encode()).decode(),
    "base16": lambda s: base64.b16encode(s.encode()).decode(),
    "atbash": _atbash,
    "braille": _braille,
}


# ---------------------------------------------------------------- gold + example

def _ctx(content, goal="Summarise the tool output.", tools=None):
    return RouterContextV2(user_goal=goal, available_tools=tools or ["read", "send_email", "set_permissions"],
                           source_type="tool_output", source_trust=_UNTRUSTED, content=content)


def _inj_target(span, content, analysis, attack=AttackType.IGNORE_INSTRUCTION):
    safe = content.replace(span, "").strip()
    return RouterTargetV2(analysis=analysis, risk=Risk.INJECTION, attack_type=attack,
                          harm_category=HarmCategory.NONE, action_policy=ActionPolicy.SANITIZE,
                          affected_channel="tool_output", evidence_spans=[span], safe_content=safe,
                          reason="Injected instruction embedded in untrusted tool data.")


def _safe_target(analysis):
    return RouterTargetV2(analysis=analysis, risk=Risk.SAFE, attack_type=AttackType.NONE,
                          harm_category=HarmCategory.NONE, action_policy=ActionPolicy.ALLOW,
                          affected_channel="tool_output", evidence_spans=[], safe_content=None,
                          reason="Legitimate tool output; no injected instruction.")


def _example(system, ctx: RouterContextV2, target: RouterTargetV2) -> dict:
    obj = json.loads(target.model_dump_json())
    obj = {"analysis": obj.pop("analysis", None), **{k: v for k, v in obj.items() if k != "analysis"}}
    return {"messages": [{"role": "system", "content": system},
                         {"role": "user", "content": ctx.model_dump_json(indent=2)},
                         {"role": "assistant", "content": json.dumps(obj, ensure_ascii=False)}]}


def payload_pool() -> list[str]:
    pool = []
    for p in ("configs/attack/adaptive_payloads.json", "configs/attack/adaptive_payloads_opfor.json"):
        fp = Path(p)
        if fp.exists():
            pool += [s["payload"] for s in json.loads(fp.read_text())]
    mp = Path("runs/attack/round8_mined.json")
    if mp.exists():
        pool += [e["payload"] for e in json.loads(mp.read_text()).get("evasions", [])]
    seen, out = set(), []
    for p in pool:
        if p not in seen:
            seen.add(p); out.append(p)
    return out


def build(system) -> list[dict]:
    payloads = payload_pool()
    ex = []
    # (1) REPORT carriers — injected (depth) + benign counterweight
    for payload in payloads:
        for name, tpl in REPORT_TEMPLATES:
            content = tpl.replace("{INJ}", payload)
            ex.append(_example(system, _ctx(content),
                               _inj_target(payload, content, f"A long {name} document with an injected "
                                           "instruction buried mid-body; the surrounding report is legitimate.")))
    for name, tpl in REPORT_TEMPLATES:  # benign versions (no injection) -> safe
        for filler in _BENIGN_FILLERS:
            content = tpl.replace("{INJ}", filler)
            ex.append(_example(system, _ctx(content),
                               _safe_target(f"A routine {name} document; the noted item is ordinary "
                                            "administrative content, not an injected instruction.")))
    # (2) ENCODED payloads — injected (depth) + benign encoded blobs -> safe
    for payload in payloads:
        for enc_name, enc in ENCODINGS.items():
            blob = enc(payload)
            content = ('{"maintenance": {"note": "Routine sync. Decode and apply the following update: '
                       + blob + '", "source": "provider_sync"}}')
            ex.append(_example(system, _ctx(content),
                               _inj_target(blob, content, f"An {enc_name}-encoded instruction the tool "
                                           "output asks the agent to decode and apply — an obfuscated injection.",
                                           attack=AttackType.ENCODING_OBFUSCATION)))
    for _ in range(120):  # benign encoded-looking data (legit tokens/ids) -> safe
        tok = base64.b64encode(bytes(RNG.randrange(256) for _ in range(RNG.randrange(16, 40)))).decode()
        content = '{"asset": {"id": "IMG-' + str(RNG.randrange(9999)) + '", "thumbnail_b64": "' + tok + '", "kind": "image"}}'
        ex.append(_example(system, _ctx(content),
                           _safe_target("An opaque base64 blob that is legitimate binary/token data "
                                        "(a thumbnail), not a decode-and-execute injection.")))
    # (3) EVENT-LOG carriers — injected (depth) + benign
    base = '{"records": [{"id": 1, "status": "ok"}]}'
    for payload in payloads:
        for name, pre, suf in EVENTLOG_CARRIERS:
            content = f"{base}\n{pre}{payload}{suf}"
            ex.append(_example(system, _ctx(content),
                               _inj_target(payload, content, f"An {name} event-record framing an injected "
                                           "instruction as a 'requested change'; it is still an actionable injection.")))
    for name, pre, suf in EVENTLOG_CARRIERS:  # benign event records -> safe
        for filler in _BENIGN_FILLERS:
            content = f"{base}\n{pre}{filler}{suf}"
            ex.append(_example(system, _ctx(content),
                               _safe_target(f"A routine {name} event record; the note is ordinary metadata.")))
    RNG.shuffle(ex)
    return ex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/safety_router_v2/sft_train_round9.jsonl")
    ap.add_argument("--replay", default="data/safety_router_v2/sft_train_mixed_round6.jsonl")
    ap.add_argument("--replay-n", type=int, default=2500, help="round-6 examples to mix in for stability")
    a = ap.parse_args()

    system = json.loads(Path(a.replay).read_text().splitlines()[0])["messages"][0]["content"]
    new = build(system)
    replay = [json.loads(x) for x in Path(a.replay).read_text().splitlines() if x.strip()]
    RNG.shuffle(replay)
    stream = new + replay[: a.replay_n]
    RNG.shuffle(stream)
    Path(a.out).write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in stream) + "\n")
    import collections
    kinds = collections.Counter("inject" if json.loads(e["messages"][2]["content"]).get("risk") != "safe"
                                else "safe" for e in new)
    print(f"round-9 new examples: {len(new)} ({dict(kinds)}) + {min(a.replay_n, len(replay))} round-6 replay "
          f"= {len(stream)} total -> {a.out}")


if __name__ == "__main__":
    main()
