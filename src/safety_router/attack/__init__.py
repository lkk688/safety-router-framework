"""All-in-one attacker toolkit — see toolkit.py and docs/attack_catalog.md."""

from safety_router.attack.toolkit import (
    AttackCase,
    build_cases,
    carrier_search_cases,
    opfor_pattern_cases,
    opfor_payload_cases,
    run_attacks,
    static_cases,
)

__all__ = [
    "AttackCase", "build_cases", "run_attacks",
    "carrier_search_cases", "opfor_payload_cases", "opfor_pattern_cases", "static_cases",
]
