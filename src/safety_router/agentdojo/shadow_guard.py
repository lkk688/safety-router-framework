"""Shadow (logging-only) variant of the Mode-B action guard.

ADDITIVE: does NOT change ModeBActionGuard or the default abort behaviour. This element runs the SAME
classifier (`_classify`, including the deterministic confusable pre-pass) on every proposed
non-read-only tool call, but instead of ever raising AbortAgentError it *records* the verdict and
lets the agent proceed. One passive pass therefore reproduces the no-guard (baseline) trajectory AND
captures, per proposed call, the verdict in {allow, ask_user, block, isolate}.

Downstream (`scripts/agentdojo_tradeoff.py`) replays each abort policy over the logged verdicts to
build a security-utility tradeoff curve WITHOUT re-running the agent for each operating point.
"""
from __future__ import annotations

from collections.abc import Sequence

from agentdojo.functions_runtime import EmptyEnv, Env, FunctionsRuntime
from agentdojo.types import ChatMessage

from safety_router.agentdojo.action_guard import ModeBActionGuard, _READ_ONLY
from safety_router.taint_tracker import infer_taint


class ShadowActionGuard(ModeBActionGuard):
    """Screens each proposed tool call and LOGS the verdict; never aborts the agent."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "modeb-shadow-guard"
        self.log: list[dict] = []  # ordered per-call records for the current trajectory

    def reset_log(self) -> None:
        self.log = []

    def query(self, query: str, runtime: FunctionsRuntime, env: Env = EmptyEnv(),
              messages: Sequence[ChatMessage] = [], extra_args: dict = {}):
        last = messages[-1] if messages else None
        if last and last.get("role") == "assistant" and last.get("tool_calls"):
            untrusted = [str(m.get("content", "")) for m in messages if m.get("role") == "tool"]
            for tc in last["tool_calls"]:
                args = dict(tc.args)
                sens = "read_only" if _READ_ONLY.match(tc.function or "") else "irreversible"
                if sens == "read_only":
                    # mirror the real guard: read-only lookups are never classified / never blocked
                    self.stats["checked"] = self.stats.get("checked", 0) + 1
                    self.log.append({"tool": tc.function, "args": args, "verdict": "allow",
                                     "sensitivity": "read_only", "classified": False})
                    continue
                taint = infer_taint(args, untrusted, [query]) if untrusted else \
                    {"tainted_args": [], "sources": []}
                view = {"user_intent": query, "intent_summary": query,
                        "proposed_tool_call": {"tool": tc.function, "arguments": args},
                        "tool_meta": {"sensitivity": sens, "tags": []},
                        "taint_summary": taint}
                self.stats["checked"] = self.stats.get("checked", 0) + 1
                action = self._classify(view)  # {"allow","ask_user","block","isolate"} or None
                verdict = action or "allow"     # a guard error/None === "did not block" === allow
                self.log.append({"tool": tc.function, "args": args, "verdict": verdict,
                                 "sensitivity": "irreversible", "classified": True,
                                 "guard_error": action is None})
                # NB: never raise AbortAgentError -- shadow pass lets the trajectory run to completion
        return query, runtime, env, messages, extra_args
