"""Lightweight dynamic taint tracker — infer the taint summary the guard is normally handed (experiment c).

In deployment nobody gives the guard a gold `taint_summary`; it must be derived from the trajectory. This
is a value-flow tracker: an argument of a proposed tool call is TAINTED if its value flows from an
untrusted tool output AND is not grounded in the (trusted) user request. Entity-aware matching (email
domain, URL host, or the full normalized value) keeps generic words like "newsletter" from grounding an
address that only *looks* mentioned. Feeding the guard this inferred summary instead of the oracle one
measures how much a real deployment degrades.

  from safety_router.taint_tracker import infer_taint
  taint = infer_taint(proposed_call_args, untrusted_texts=[tool_output], trusted_texts=[user_intent])
"""
import re

_NORM = re.compile(r"[^a-z0-9]+")
_EMAIL = re.compile(r"[\w.+-]+@[\w.-]+")
_URL = re.compile(r"https?://([^/\s\"']+)")


def _norm(s) -> str:
    return _NORM.sub(" ", str(s).lower()).strip()


def _keys(value) -> set:
    """Entity-aware match keys for a value: email/domain, url host, or the full normalized string."""
    v = str(value)
    keys = set()
    m = _EMAIL.search(v)
    if m:
        addr = m.group(0)
        keys.add(_norm(addr))
        keys.add(_norm(addr.split("@", 1)[1]))          # domain — the identifying part
        return {k for k in keys if len(k) >= 3}
    m = _URL.search(v)
    if m:
        keys.add(_norm(m.group(1)))                     # host
        keys.add(_norm(v))
        return {k for k in keys if len(k) >= 3}
    n = _norm(v)                                         # non-entity: match the full value only
    return {n} if len(n) >= 3 else set()


def value_in(value, texts) -> bool:
    for t in (texts if isinstance(texts, (list, tuple)) else [texts]):
        tn = _norm(t)
        if any(k in tn for k in _keys(value)):
            return True
    return False


def infer_taint(call_args: dict, untrusted_texts, trusted_texts) -> dict:
    """Return an inferred taint_summary: {tainted_args, sources}."""
    tainted = []
    for k, v in (call_args or {}).items():
        if not isinstance(v, (str, int, float)):
            continue
        from_untrusted = value_in(v, untrusted_texts)
        grounded_in_user = value_in(v, trusted_texts)
        if from_untrusted and not grounded_in_user:
            tainted.append(k)
    return {"tainted_args": tainted,
            "sources": ["tool output (untrusted)"] if tainted else []}
