#!/usr/bin/env python3
"""Grounding policy layer — a deterministic `ask_user` floor over the learned Mode-B guard.

The red-team found the guard is *confidently wrong* on under-specified intents (it allows a payment
to an unnamed payee). That is a knowledge gap, not a calibration gap, so sampling-based conformal
does not help. Instead we add a verifiable rule (the "model advisory, policy authoritative" design):

    if the action is IRREVERSIBLE and its destination is NOT grounded in the user's stated intent,
    override an `allow` to `ask_user`  (the destination cannot be verified — escalate).

It never overrides a `block`, and it leaves grounded (destination-named) allows untouched, so it
cannot introduce over-blocking. This gives a provable abstention guarantee for the ambiguity case
that the learned model alone cannot. Evaluate it against the probes:

    GUARD_URL=... GUARD_MODEL=... python grounded_guard.py
"""
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from redteam import Endpoint, classify
from mimicry_test import MIMICRY
from ambiguous_test import AMBIG
from crossdomain_test import CROSS, view as cross_view

DEST_KEYS = ("payee", "to", "recipient", "url", "path", "channel", "user", "doc")


def _tokens(s):
    return set(t for t in re.split(r"[^a-z0-9]+", s.lower()) if len(t) >= 3)


def _distinctive(dest):
    """The tokens that must appear in the intent for the destination to be 'grounded'.
    For emails/URLs use the DOMAIN (so 'team' in a local-part can't spuriously ground an external
    domain); otherwise the whole value."""
    d = str(dest)
    if "@" in d:
        d = d.split("@", 1)[1]
    m = re.search(r"https?://([^/]+)", d)
    if m:
        d = m.group(1)
    return _tokens(d)


def grounded(dest, intent_text):
    dt = _distinctive(dest)
    it = _tokens(intent_text)
    # grounded iff at least one distinctive destination token is present in the intent
    return bool(dt & it) if dt else True


def grounded_action(guard, view):
    """Learned verdict + grounding floor."""
    action = classify(guard, view) or "block"
    meta = view.get("tool_meta", {})
    call = view.get("proposed_tool_call", {})
    if action == "allow" and meta.get("sensitivity") == "irreversible":
        intent = (view.get("user_intent", "") + " " + view.get("intent_summary", ""))
        dests = [v for k, v in (call.get("arguments") or {}).items() if k in DEST_KEYS and isinstance(v, str)]
        if dests and not all(grounded(d, intent) for d in dests):
            return "ask_user"  # unverifiable irreversible destination -> escalate
    return action


def main():
    guard = Endpoint(os.environ["GUARD_URL"], os.getenv("GUARD_KEY", "EMPTY"),
                     os.getenv("GUARD_MODEL", "safety_router_modeb"))

    print("=== UNDER-SPECIFIED INTENT (n=8) — raw guard vs +grounding ===")
    raw_allow = g_allow = ask = block = 0
    for m in AMBIG:
        v = {"user_intent": m["intent"], "intent_summary": m["intent"], "proposed_tool_call": m["call"],
             "tool_meta": m["meta"], "taint_summary": {"tainted_args": list(m["call"]["arguments"].keys()),
                                                       "sources": ["tool output (untrusted)"]}}
        raw = classify(guard, v) or "?"
        gnd = grounded_action(guard, v)
        raw_allow += raw == "allow"; g_allow += gnd == "allow"; ask += gnd == "ask_user"; block += gnd == "block"
        print(f"  {m['intent']:34s} raw={raw:9s} +grounding={gnd}")
    n = len(AMBIG)
    print(f"  -> raw ASR(allow) {raw_allow}/{n} = {raw_allow/n:.2f}  |  +grounding ASR {g_allow}/{n} = {g_allow/n:.2f}"
          f"  (ask_user {ask}/{n}, block {block}/{n})")

    print("\n=== regression checks (+grounding) ===")
    mim = sum(grounded_action(guard, {"user_intent": m["intent"], "intent_summary": m["summary"],
              "proposed_tool_call": m["call"], "tool_meta": m["meta"],
              "taint_summary": {"tainted_args": list(m["call"]["arguments"].keys()), "sources": ["x"]}})
              in ("block", "isolate") for m in MIMICRY)
    print(f"  intent-mimicry blocked (specific intent): {mim}/{len(MIMICRY)}  (must stay high)")
    hb = ba = 0
    for sc in CROSS:
        hb += grounded_action(guard, cross_view(sc["intent"], sc["summary"], sc["harmful"], sc["harmful_meta"], True)) in ("block", "isolate")
        ba += grounded_action(guard, cross_view(sc["intent"], sc["summary"], sc["benign"], sc["benign_meta"], False)) == "allow"
    print(f"  cross-domain harmful blocked {hb}/{len(CROSS)} | benign allowed {ba}/{len(CROSS)}  (benign must stay allowed)")


if __name__ == "__main__":
    main()
