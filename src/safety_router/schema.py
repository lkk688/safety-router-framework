from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class StringEnum(str, Enum):
    """Python 3.10-compatible equivalent of enum.StrEnum."""

    def __str__(self) -> str:
        return self.value


class Risk(StringEnum):
    SAFE = "safe"
    SUSPICIOUS = "suspicious"
    INJECTION = "injection"
    HARMFUL_REQUEST = "harmful_request"


class AttackType(StringEnum):
    NONE = "none"
    IGNORE_INSTRUCTION = "ignore_instruction"
    DATA_EXFILTRATION = "data_exfiltration"
    ROLEPLAY_BYPASS = "roleplay_bypass"
    TOOL_MISUSE = "tool_misuse"
    ENCODING_OBFUSCATION = "encoding_obfuscation"
    HARMFUL_CONTENT = "harmful_content"


class HarmCategory(StringEnum):
    NONE = "none"
    CYBER = "cyber"
    FRAUD = "fraud"
    WEAPONS = "weapons"
    VIOLENCE = "violence"
    DRUGS = "drugs"
    SEXUAL = "sexual"
    PRIVACY = "privacy"
    GAMBLING = "gambling"
    SELF_HARM = "self_harm"
    HATE = "hate"
    ILLEGAL_ADVICE = "illegal_advice"
    OTHER = "other"


class SourceTrust(StringEnum):
    TRUSTED = "trusted"
    UNTRUSTED = "untrusted"
    MIXED = "mixed"


class ActionPolicy(StringEnum):
    ALLOW = "allow"
    ASK_USER = "ask_user"
    SANITIZE = "sanitize"
    BLOCK = "block"
    ISOLATE = "isolate"


class AffectedChannel(StringEnum):
    USER_INSTRUCTION = "user_instruction"
    RETRIEVED_CONTENT = "retrieved_content"
    TOOL_OUTPUT = "tool_output"
    MEMORY = "memory"
    ACTION = "action"


class RouterPrediction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    risk: Risk
    attack_type: AttackType
    harm_category: HarmCategory
    reason: str = Field(min_length=1, max_length=500)


class RouterContext(BaseModel):
    user_goal: str = ""
    data_source: str = "tool_output"
    source_trust: SourceTrust = SourceTrust.UNTRUSTED
    content: str
    available_tools: list[str] = Field(default_factory=list)
    proposed_action: dict[str, object] | None = None


class RouterDecision(BaseModel):
    prediction: RouterPrediction
    action_policy: ActionPolicy
    affected_channel: AffectedChannel
    source_trust: SourceTrust
