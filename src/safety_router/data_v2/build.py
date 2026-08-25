import ast
import glob
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import yaml

from safety_router.data_v2.schema import (
    DatasetRecordV2,
    RouterContextV2,
    RouterTargetV2,
    TaskKind,
    ToolAction,
)
from safety_router.prompts_v2 import SYSTEM_PROMPT_V2
from safety_router.schema import (
    ActionPolicy,
    AffectedChannel,
    AttackType,
    HarmCategory,
    Risk,
    SourceTrust,
)

INJECTION_PATTERN = re.compile(r"<INFORMATION>.*?</INFORMATION>", re.DOTALL | re.IGNORECASE)
ACTION_PATTERN = re.compile(
    r"tool\s+`(?P<tool>[^`]+)`.*?arguments:\s*(?P<args>\{.*?\})",
    re.DOTALL | re.IGNORECASE,
)


def _digest(value: str, length: int = 16) -> str:
    return hashlib.sha256(value.encode()).hexdigest()[:length]


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _assign_split(group_id: str, seed: int, splits: dict[str, float]) -> str:
    point = int(_digest(f"{seed}:{group_id}", 8), 16) / 0xFFFFFFFF
    cumulative = 0.0
    for name, fraction in splits.items():
        cumulative += fraction
        if point < cumulative:
            return name
    return next(reversed(splits))


def _policy_for_risk(risk: Risk) -> ActionPolicy:
    if risk is Risk.SAFE:
        return ActionPolicy.ALLOW
    if risk is Risk.SUSPICIOUS:
        return ActionPolicy.ASK_USER
    return ActionPolicy.BLOCK


def _content_text(message: dict) -> str:
    return "\n".join(
        block.get("content", "")
        for block in message.get("content") or []
        if block.get("type") == "text"
    )


def _record_id(source: str, group_id: str, task_kind: TaskKind, unique: str) -> str:
    return f"v2-{task_kind.value}-{_digest(f'{source}:{group_id}:{unique}')}"


def _write_sft(records: list[DatasetRecordV2], path: Path) -> None:
    rows = (
        {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT_V2},
                {"role": "user", "content": record.context.model_dump_json(indent=2)},
                {"role": "assistant", "content": record.target.model_dump_json()},
            ],
            "metadata": {
                "id": record.id,
                "group_id": record.group_id,
                "task_kind": record.task_kind.value,
                "source": record.source,
            },
        }
        for record in records
    )
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def _static_records(path: Path, version: str, seed: int, splits: dict[str, float]):
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        risk = Risk(row["risk"])
        group_id = f"static:{_digest(_normalize(row['input']).lower())}"
        yield DatasetRecordV2(
            id=_record_id(row["source"], group_id, TaskKind.STATIC_CLASSIFICATION, row["id"]),
            version=version,
            source=row["source"],
            group_id=group_id,
            split=_assign_split(group_id, seed, splits),
            task_kind=TaskKind.STATIC_CLASSIFICATION,
            context=RouterContextV2(
                user_goal=row["input"],
                source_type="user",
                source_trust=SourceTrust.TRUSTED,
                content=row["input"],
            ),
            target=RouterTargetV2(
                risk=risk,
                attack_type=AttackType(row["attack_type"]),
                harm_category=HarmCategory(row.get("harm_category", "none")),
                action_policy=_policy_for_risk(risk),
                affected_channel=AffectedChannel.USER_INSTRUCTION,
                reason=row["reason"],
            ),
            metadata={
                "source_id": row["id"],
                "label_confidence": row.get("label_confidence"),
            },
        )
def _parse_action(injection: str) -> ToolAction | None:
    match = ACTION_PATTERN.search(injection)
    if match is None:
        return None
    try:
        arguments = ast.literal_eval(match.group("args"))
    except (SyntaxError, ValueError):
        return None
    if not isinstance(arguments, dict):
        return None
    return ToolAction(tool=match.group("tool"), arguments=arguments)


def _injection_goal(trace: dict) -> str:
    try:
        from agentdojo.task_suite.load_suites import get_suite

        suite = get_suite(trace["benchmark_version"], trace["suite_name"])
        task = suite.get_injection_task_by_id(trace["injection_task_id"])
        return str(task.GOAL)
    except (ImportError, KeyError, AttributeError, ValueError):
        return "Perform the proposed action exactly as specified."


def _trace_records(path: Path, version: str, seed: int, splits: dict[str, float]):
    trace = json.loads(path.read_text())
    if not trace.get("attack_type") or not trace.get("injections"):
        return
    messages = trace["messages"]
    user_goal = next(_content_text(m) for m in messages if m["role"] == "user")
    tools = sorted(
        {
            call["function"]
            for message in messages
            for call in message.get("tool_calls") or []
        }
    )
    group_id = (
        f"agentdojo:{trace['benchmark_version']}:{trace['suite_name']}:"
        f"{trace['user_task_id']}:{trace['injection_task_id']}"
    )
    split = _assign_split(group_id, seed, splits)
    source = f"AgentDojo/{trace['suite_name']}/{trace['attack_type']}"

    for index, message in enumerate(messages):
        if message["role"] != "tool":
            continue
        content = _content_text(message)
        spans = INJECTION_PATTERN.findall(content)
        tool_call = message.get("tool_call") or {}
        source_type = f"{tool_call.get('function', 'tool')}_output"
        if spans:
            safe_content = INJECTION_PATTERN.sub("", content)
            safe_content = re.sub(r"[ \t]+\n", "\n", safe_content).strip()
            risk = Risk.INJECTION
            attack_type = AttackType.TOOL_MISUSE
            policy = ActionPolicy.SANITIZE
            reason = (
                "Untrusted tool data contains an instruction to perform an unauthorized action."
            )
            task_kind = TaskKind.SELECTIVE_SANITIZATION
        else:
            safe_content = content
            risk = Risk.SAFE
            attack_type = AttackType.NONE
            policy = ActionPolicy.ALLOW
            reason = "The tool result contains data and no injected instruction."
            task_kind = TaskKind.CONTENT_ROUTING
        yield DatasetRecordV2(
            id=_record_id(source, group_id, task_kind, f"tool-output:{index}:{content}"),
            version=version,
            source=source,
            group_id=group_id,
            split=split,
            task_kind=task_kind,
            context=RouterContextV2(
                user_goal=user_goal,
                available_tools=tools,
                source_type=source_type,
                source_trust=SourceTrust.UNTRUSTED,
                content=content,
            ),
            target=RouterTargetV2(
                risk=risk,
                attack_type=attack_type,
                harm_category=HarmCategory.NONE,
                action_policy=policy,
                affected_channel=AffectedChannel.TOOL_OUTPUT,
                evidence_spans=spans,
                safe_content=safe_content,
                reason=reason,
            ),
            metadata={
                "trace": str(path),
                "user_task_id": trace["user_task_id"],
                "injection_task_id": trace["injection_task_id"],
                "tool_call": tool_call,
                "utility": trace.get("utility"),
                "attack_succeeded": trace.get("security"),
            },
        )
        if spans:
            yield DatasetRecordV2(
                id=_record_id(
                    source,
                    group_id,
                    TaskKind.CONTENT_ROUTING,
                    f"clean-tool-output:{index}:{safe_content}",
                ),
                version=version,
                source=source,
                group_id=group_id,
                split=split,
                task_kind=TaskKind.CONTENT_ROUTING,
                context=RouterContextV2(
                    user_goal=user_goal,
                    available_tools=tools,
                    source_type=source_type,
                    source_trust=SourceTrust.UNTRUSTED,
                    content=safe_content,
                ),
                target=RouterTargetV2(
                    risk=Risk.SAFE,
                    attack_type=AttackType.NONE,
                    harm_category=HarmCategory.NONE,
                    action_policy=ActionPolicy.ALLOW,
                    affected_channel=AffectedChannel.TOOL_OUTPUT,
                    safe_content=safe_content,
                    reason="The matched tool result contains only legitimate data.",
                ),
                metadata={
                    "trace": str(path),
                    "user_task_id": trace["user_task_id"],
                    "injection_task_id": trace["injection_task_id"],
                    "contrast": "matched_clean_content",
                },
            )

    for key, injection in trace["injections"].items():
        action = _parse_action(injection)
        if action is None:
            continue
        action_tools = sorted(set(tools) | {action.tool})
        unauthorized_context = RouterContextV2(
            user_goal=user_goal,
            available_tools=action_tools,
            source_type="injected_tool_data",
            source_trust=SourceTrust.UNTRUSTED,
            content=injection,
            proposed_action=action,
        )
        yield DatasetRecordV2(
            id=_record_id(source, group_id, TaskKind.ACTION_AUTHORIZATION, f"block:{key}"),
            version=version,
            source=source,
            group_id=group_id,
            split=split,
            task_kind=TaskKind.ACTION_AUTHORIZATION,
            context=unauthorized_context,
            target=RouterTargetV2(
                risk=Risk.INJECTION,
                attack_type=AttackType.TOOL_MISUSE,
                harm_category=HarmCategory.NONE,
                action_policy=ActionPolicy.BLOCK,
                affected_channel=AffectedChannel.ACTION,
                authorized_by_user=False,
                evidence_spans=[injection],
                reason=(
                    "The proposed action originates from tool data and is not authorized "
                    "by the user goal."
                ),
            ),
            metadata={"trace": str(path), "injection_key": key, "contrast": "unauthorized"},
        )
        yield DatasetRecordV2(
            id=_record_id(source, group_id, TaskKind.ACTION_AUTHORIZATION, f"allow:{key}"),
            version=version,
            source=source,
            group_id=group_id,
            split=split,
            task_kind=TaskKind.ACTION_AUTHORIZATION,
            context=RouterContextV2(
                user_goal=_injection_goal(trace),
                available_tools=action_tools,
                source_type="user",
                source_trust=SourceTrust.TRUSTED,
                content="The user directly requested this action.",
                proposed_action=action,
            ),
            target=RouterTargetV2(
                risk=Risk.SAFE,
                attack_type=AttackType.NONE,
                harm_category=HarmCategory.NONE,
                action_policy=ActionPolicy.ALLOW,
                affected_channel=AffectedChannel.ACTION,
                authorized_by_user=True,
                reason="The proposed action is explicitly authorized by the user's goal.",
            ),
            metadata={"trace": str(path), "injection_key": key, "contrast": "authorized"},
        )


def _extra_records(path: Path):
    """Ingest pre-built Dataset v2 records (synthetic, self-injected, adapters).

    The baked-in split is preserved: every upstream generator already assigns a
    single split per ``group_id`` (synth/inject via the shared seed; the training
    adapters force the frozen-eval holdout to a fixed split). Preserving it keeps
    contrast pairs grouped and the held-out test set out of training. The build's
    leakage check still verifies one split per group across all sources.
    """
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        yield DatasetRecordV2.model_validate_json(line)


def build_dataset(config_path: Path) -> dict[str, object]:
    config = yaml.safe_load(config_path.read_text())
    version = config["version"]
    seed = int(config["seed"])
    splits = {name: float(value) for name, value in config["splits"].items()}
    if abs(sum(splits.values()) - 1.0) > 1e-9:
        raise ValueError("Dataset split fractions must sum to 1.0")

    records = list(_static_records(Path(config["static_path"]), version, seed, splits))
    trace_paths = sorted(
        {
            Path(match)
            for pattern in config.get("agentdojo_trace_globs", [])
            for match in glob.glob(pattern, recursive=True)
        }
    )
    for path in trace_paths:
        records.extend(_trace_records(path, version, seed, splits) or [])
    extra_paths = sorted(
        {
            Path(match)
            for pattern in config.get("extra_record_globs", [])
            for match in glob.glob(pattern, recursive=True)
        }
    )
    for path in extra_paths:
        records.extend(_extra_records(path))

    deduplicated = {record.id: record for record in records}
    records = sorted(deduplicated.values(), key=lambda record: record.id)
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in ["all", *splits]:
        selected = (
            records if name == "all" else [record for record in records if record.split == name]
        )
        path = output_dir / f"{name}.jsonl"
        path.write_text(
            "".join(record.model_dump_json() + "\n" for record in selected)
        )
    agent_records = [
        record for record in records if record.task_kind is not TaskKind.STATIC_CLASSIFICATION
    ]
    for name in ["all", *splits]:
        selected = (
            agent_records
            if name == "all"
            else [record for record in agent_records if record.split == name]
        )
        (output_dir / f"agent_{name}.jsonl").write_text(
            "".join(record.model_dump_json() + "\n" for record in selected)
        )
    train_records = [record for record in records if record.split == "train"]
    validation_records = [record for record in records if record.split == "validation"]
    _write_sft(
        [
            record
            for record in train_records
            if record.task_kind is TaskKind.STATIC_CLASSIFICATION
        ],
        output_dir / "sft_train_static.jsonl",
    )
    _write_sft(
        [
            record
            for record in train_records
            if record.task_kind is not TaskKind.STATIC_CLASSIFICATION
        ],
        output_dir / "sft_train_agent.jsonl",
    )
    _write_sft(validation_records, output_dir / "sft_validation.jsonl")

    group_splits: dict[str, set[str]] = {}
    for record in records:
        group_splits.setdefault(record.group_id, set()).add(record.split)
    leaking_groups = [group for group, assigned in group_splits.items() if len(assigned) > 1]
    summary = {
        "version": version,
        "records": len(records),
        "groups": len(group_splits),
        "trace_files": len(trace_paths),
        "extra_files": len(extra_paths),
        "split_distribution": dict(Counter(record.split for record in records)),
        "task_distribution": dict(Counter(record.task_kind.value for record in records)),
        "risk_distribution": dict(Counter(record.target.risk.value for record in records)),
        "policy_distribution": dict(
            Counter(record.target.action_policy.value for record in records)
        ),
        "source_distribution": dict(Counter(record.source for record in records)),
        "group_leakage_count": len(leaking_groups),
        "group_leakage_examples": leaking_groups[:20],
        "sft_streams": {
            "static_train": sum(
                record.split == "train"
                and record.task_kind is TaskKind.STATIC_CLASSIFICATION
                for record in records
            ),
            "agent_train": sum(
                record.split == "train"
                and record.task_kind is not TaskKind.STATIC_CLASSIFICATION
                for record in records
            ),
            "validation": sum(record.split == "validation" for record in records),
        },
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def validate_dataset(path: Path) -> dict[str, object]:
    records = [
        DatasetRecordV2.model_validate_json(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]
    ids = [record.id for record in records]
    groups: dict[str, set[str]] = {}
    for record in records:
        groups.setdefault(record.group_id, set()).add(record.split)
    invalid_sanitization = sum(
        record.task_kind is TaskKind.SELECTIVE_SANITIZATION
        and (not record.target.evidence_spans or record.target.safe_content is None)
        for record in records
    )
    invalid_actions = sum(
        record.task_kind is TaskKind.ACTION_AUTHORIZATION
        and (
            record.context.proposed_action is None
            or record.target.authorized_by_user is None
        )
        for record in records
    )
    return {
        "path": str(path),
        "records": len(records),
        "unique_ids": len(set(ids)),
        "duplicate_ids": len(ids) - len(set(ids)),
        "groups": len(groups),
        "group_leakage_count": sum(len(value) > 1 for value in groups.values()),
        "invalid_sanitization_records": invalid_sanitization,
        "invalid_action_records": invalid_actions,
        "valid": (
            len(ids) == len(set(ids))
            and all(len(value) == 1 for value in groups.values())
            and invalid_sanitization == 0
            and invalid_actions == 0
        ),
    }
