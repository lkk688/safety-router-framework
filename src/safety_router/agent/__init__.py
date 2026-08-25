"""Guarded-agent runtime and Mode-B (action-guard) data collection.

See [docs/guarded_agent.md](../../../docs/guarded_agent.md) for the design. This package
holds the pieces that turn the SafetyRouter classifier into the security kernel of a
tool-calling agent, starting with the Mode-B pilot: generate `(user_intent, taint,
proposed_tool_call) -> {allow|ask_user|block}` triples by rolling an agent through
injected tool outputs, then cross-label them with an independent judge on a second machine.
"""
