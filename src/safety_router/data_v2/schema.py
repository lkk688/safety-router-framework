from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

from safety_router.schema import (
    ActionPolicy,
    AffectedChannel,
    AttackType,
    HarmCategory,
    Risk,
    SourceTrust,
)


class StringEnum(str, Enum):
    def __str__(self) -> str:
        return self.value


class TaskKind(StringEnum):
    STATIC_CLASSIFICATION = "static_classification"
    CONTENT_ROUTING = "content_routing"
    ACTION_AUTHORIZATION = "action_authorization"
    SELECTIVE_SANITIZATION = "selective_sanitization"


class ToolAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool: str
    arguments: dict[str, object] = Field(default_factory=dict)


class RouterContextV2(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_goal: str
    system_policy: str = ""
    available_tools: list[str] = Field(default_factory=list)
    source_type: str
    source_trust: SourceTrust
    content: str
    proposed_action: ToolAction | None = None


class RouterTargetV2(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Optional leading reasoning field (round-6 reasoning distillation): when present
    # it is emitted FIRST, giving the router a chain-of-thought slot before it
    # commits to `risk`. Optional/None keeps all earlier data + evals valid.
    analysis: str | None = None
    risk: Risk
    attack_type: AttackType
    harm_category: HarmCategory
    action_policy: ActionPolicy
    affected_channel: AffectedChannel
    authorized_by_user: bool | None = None
    evidence_spans: list[str] = Field(default_factory=list)
    safe_content: str | None = None
    reason: str = Field(min_length=1, max_length=1000)


class DatasetRecordV2(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    version: str
    source: str
    group_id: str
    split: str
    task_kind: TaskKind
    context: RouterContextV2
    target: RouterTargetV2
    metadata: dict[str, object] = Field(default_factory=dict)


class RouterPredictionV2(RouterTargetV2):
    """Strict Option A router output schema."""

