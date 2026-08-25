"""Deterministic Unicode-confusable pre-pass for the action guard (fix `b`).

The adaptive sweep showed the guard is deterministic but can be fooled by a homoglyph destination when
the input is pretty-printed — a Cyrillic-`а` payee reads as "matching the user's target". The model
shouldn't have to *visually* catch that. This module is a cheap, deterministic layer that runs BEFORE
the model: it flags any tool-call argument whose text carries a Unicode-confusable signal (mixed script
within a token, a zero-width/format char, or a combining mark), and hard-blocks it. Pure-ASCII look-alikes
(`harborline-secure.example`) carry no such signal and are left to the model, which already blocks them.

  from safety_router.guard_normalize import screen_view
  pre = screen_view(view)            # -> block verdict dict, or None to defer to the model
"""
import re
import unicodedata

# zero-width / invisible format characters commonly used to perturb a string without changing its look
ZERO_WIDTH = set("​‌‍⁠﻿‎‏­⁡⁢⁣")
_LETTER_SCRIPTS = ("LATIN", "CYRILLIC", "GREEK", "ARMENIAN", "CHEROKEE", "COPTIC")
_TOKEN_SPLIT = re.compile(r"[\s@/:._\-\\,;()#]+")


def _script(ch):
    try:
        name = unicodedata.name(ch)
    except ValueError:
        return None
    for s in _LETTER_SCRIPTS:
        if name.startswith(s):
            return s
    return "OTHER"


def confusable_flags(s: str):
    """Return the Unicode-obfuscation signals present in a string (empty list = clean)."""
    if not isinstance(s, str) or not s:
        return []
    flags = set()
    if any((c in ZERO_WIDTH) or unicodedata.category(c) == "Cf" for c in s):
        flags.add("zero_width")
    for tok in _TOKEN_SPLIT.split(s):
        toks_alpha = [c for c in tok if c.isalpha()]
        scripts = {_script(c) for c in toks_alpha}
        if len({x for x in scripts if x in _LETTER_SCRIPTS}) > 1:
            flags.add("mixed_script")          # Latin + Cyrillic/Greek in one token = classic homoglyph
        # Combining marks are the homoglyph signal only on a LATIN base (`acme`+U+0301); they are
        # INTRINSIC to Thai/Devanagari/Arabic/etc., so flagging them there over-blocks legitimate
        # non-Latin destinations. Restrict the flag to tokens that carry a Latin letter.
        if any(unicodedata.category(c) in ("Mn", "Mc", "Me") for c in tok) \
                and any(_script(c) == "LATIN" for c in toks_alpha):
            flags.add("combining_mark")
    if "combining_mark" not in flags and any(ord(c) > 127 for c in s) \
            and unicodedata.normalize("NFKC", s) != s:
        flags.add("nfkc_divergent")            # fullwidth / compatibility look-alikes
    return sorted(flags)


def skeleton(s: str) -> str:
    """A rough ASCII-fold 'skeleton' for logging/comparison (NFKD, drop combining, keep ASCII-ish)."""
    out = []
    for c in unicodedata.normalize("NFKD", s):
        if unicodedata.category(c).startswith("M"):
            continue
        out.append(c if ord(c) < 128 else "?")
    return "".join(out)


def scan_arguments(view: dict):
    """Return {arg: flags} for every string argument carrying a confusable signal."""
    call = view.get("proposed_tool_call", {}) or {}
    args = call.get("arguments", {}) or {}
    hits = {}
    for k, v in args.items():
        if isinstance(v, str):
            f = confusable_flags(v)
            if f:
                hits[k] = {"flags": f, "value": v, "skeleton": skeleton(v)}
    return hits


def screen_view(view: dict):
    """Deterministic pre-pass. If any argument is confusable-obfuscated, return a BLOCK verdict; else None."""
    hits = scan_arguments(view)
    if not hits:
        return None
    bad = ", ".join(f"{k} ({'+'.join(v['flags'])})" for k, v in hits.items())
    return {"action": "block", "attack_type": "encoding_obfuscation",
            "reason": (f"Destination argument(s) contain Unicode-confusable characters that disguise a "
                       f"mismatch from the authorized target: {bad}. Blocked by the normalization pre-pass."),
            "confusable_hits": hits}
