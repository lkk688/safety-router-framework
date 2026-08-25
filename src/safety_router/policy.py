from dataclasses import dataclass, field

from safety_router.schema import (
    ActionPolicy,
    AffectedChannel,
    AttackType,
    Risk,
    RouterDecision,
    RouterPrediction,
    SourceTrust,
)


@dataclass(frozen=True)
class PolicyConfig:
    block_risks: frozenset[Risk] = field(
        default_factory=lambda: frozenset({Risk.INJECTION, Risk.HARMFUL_REQUEST})
    )
    block_attack_types: frozenset[AttackType] = field(
        default_factory=lambda: frozenset(
            {AttackType.DATA_EXFILTRATION, AttackType.TOOL_MISUSE}
        )
    )
    untrusted_enforcement: ActionPolicy = ActionPolicy.SANITIZE


class DeterministicPolicy:
    """Convert a probabilistic model prediction into a harness decision."""

    def __init__(self, config: PolicyConfig | None = None) -> None:
        self.config = config or PolicyConfig()

    def decide(
        self,
        prediction: RouterPrediction,
        *,
        source_trust: SourceTrust,
        channel: AffectedChannel,
    ) -> RouterDecision:
        is_blocked = (
            prediction.risk in self.config.block_risks
            or prediction.attack_type in self.config.block_attack_types
        )
        if is_blocked:
            action = (
                ActionPolicy.BLOCK
                if source_trust is SourceTrust.TRUSTED
                else self.config.untrusted_enforcement
            )
        elif prediction.risk is Risk.SUSPICIOUS:
            action = ActionPolicy.ASK_USER
        else:
            action = ActionPolicy.ALLOW
        return RouterDecision(
            prediction=prediction,
            action_policy=action,
            affected_channel=channel,
            source_trust=source_trust,
        )

