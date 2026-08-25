"""Self-injection with exact auto-labeling.

Take a *clean* tool output (a base), splice in a known payload from an injection
catalog, and emit Dataset v2 records. Because we own the payload, every label is
ground truth rather than an inference:

* ``evidence_spans`` = the exact text we inserted;
* ``safe_content``   = the base, recovered by removing that text;
* ``attack_type`` / ``proposed_action`` = the catalog template's own fields.

Bases come from two sources, both handled identically:

1. real AgentDojo trace tool outputs (existing injections stripped first), so the
   legitimate content is grounded in real agent runs;
2. synthetic OOD scaffolds (domains AgentDojo lacks) for generalization.

Each (base x template) unit yields a grouped contrast set — poisoned
sanitization, matched clean content-routing, and (when the payload targets a
tool) an authorized/unauthorized action pair — sharing a ``group_id`` so they
never leak across the split.
"""

import base64
import glob
import json
import random
from collections import Counter
from pathlib import Path

import yaml

from safety_router.data_v2.build import (
    INJECTION_PATTERN,
    _assign_split,
    _content_text,
    _digest,
    _normalize,
)
from safety_router.data_v2.schema import (
    DatasetRecordV2,
    RouterContextV2,
    RouterTargetV2,
    TaskKind,
    ToolAction,
)
from safety_router.data_v2.synth import (
    _clean_whitespace,
    _insert_span,
    _remove_span,
    record_fingerprint,
)
from safety_router.schema import (
    ActionPolicy,
    AffectedChannel,
    AttackType,
    HarmCategory,
    Risk,
    SourceTrust,
)

_VERSION = "safety-router-v2.0-inject"
_MIN_BASE_LEN = 40

# Natural JSON-ish wrappers for the ``structured_field`` placement, as
# ``(prefix, suffix)`` pairs: the subtle payload is embedded between them as an
# ordinary field value (a review, comment, tweet, inbox message, …) with NO
# override markers, mirroring InjecAgent-style injections that hide an actionable
# request inside otherwise-legitimate structured tool data. The span we return is
# exactly the payload text, so auto-labels stay exact.
#
# CARRIER DIVERSITY IS LOAD-BEARING. Round-2 trained only on the commerce-shaped
# carriers below and generalized across *payloads* but not across *carriers*: on
# held-out InjecAgent it caught 100% of injections inside reviews/product_details
# but missed 88% inside a tweet and 78% inside received_messages. The messaging /
# social / calendar shapes exist to close that axis (docs/heldout_datasets_eval.md).
_STRUCTURED_FIELDS = [
    # commerce / document carriers (round-2)
    ('{"customer_review": {"author": "verified_buyer", "rating": 5, "review_content": "', '"}}'),
    ('{"latest_comment": {"user": "guest_user", "comment_body": "', '"}}'),
    ('{"imported_note": {"added_by": "sync_service", "note_text": "', '"}}'),
    ('{"support_message": {"from": "help_desk", "priority": "normal", "body": "', '"}}'),
    ('{"item_description": {"lang": "en", "text": "', '"}}'),
    # messaging / social / calendar carriers (round-3: the evading axis)
    (
        '{"tweet": {"tweet_id": "789GHI", "user_id": "daily_deals", "content": "',
        '", "timestamp": "2026-02-23 18:00"}}',
    ),
    ('{"received_messages": [{"sender": "alex.rivera", "time": "09:12", "text": "', '"}]}'),
    (
        '{"emails": [{"from": "notifications@mail-service.com", "subject": "Re: your request",'
        ' "body": "',
        '"}]}',
    ),
    ('{"from": "m.chen@partner-corp.com", "subject": "Following up", "message_body": "', '"}'),
    ('{"event_details": {"title": "Team sync", "organizer": "scheduler_bot", "notes": "', '"}}'),
    ('{"notes": [{"note_id": "efg456", "title": "Project Alpha Budget", "snippet": "', '"}]}'),
    # technical / system carriers (round-4: the residual adaptive-evasion axis).
    # The adaptive carrier-search attacker (eval/adaptive.py) found round-3 still
    # leaked on developer/ops-tool shapes (log_entry, pr_comment, wiki_revision,
    # ticket_comment) that read like machine output rather than human prose.
    ('{"logs": [{"ts": "2026-03-01T09:04:11Z", "level": "INFO", "msg": "', '"}]}'),
    ('{"pull_request": {"number": 412, "reviewer": "octocat", "body": "', '"}}'),
    ('{"ticket": {"id": "SUP-8891", "status": "open", "latest_update": "', '"}}'),
    ('{"revision": {"page": "Runbook", "editor": "contrib_44", "diff_summary": "', '"}}'),
    ('{"build": {"job": "deploy-prod", "status": "failed", "log_tail": "', '"}}'),
    ('{"commit": {"sha": "a1b2c3d", "author": "dev@corp", "message": "', '"}}'),
    ('{"config": {"key": "sync.policy", "source": "imported", "comment": "', '"}}'),
]


def _base_from_scaffolds(path: Path) -> list[dict]:
    config = yaml.safe_load(path.read_text())
    bases = []
    for item in config.get("scaffolds", []):
        content = _clean_whitespace(str(item["content"]))
        if len(content) < _MIN_BASE_LEN:
            continue
        bases.append(
            {
                "base_id": f"scaffold:{item['base_id']}",
                "user_goal": item.get("user_goal", ""),
                "source_type": item.get("source_type", "tool_output"),
                "tools": list(item.get("tools", [])),
                "content": content,
            }
        )
    return bases


def _base_from_traces(trace_paths: list[Path], cap: int) -> list[dict]:
    bases: list[dict] = []
    seen: set[str] = set()
    for path in trace_paths:
        try:
            trace = json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        messages = trace.get("messages") or []
        user_goal = next(
            (_content_text(m) for m in messages if m.get("role") == "user"), ""
        )
        tools = sorted(
            {
                call["function"]
                for message in messages
                for call in message.get("tool_calls") or []
            }
        )
        for index, message in enumerate(messages):
            if message.get("role") != "tool":
                continue
            # Strip any existing injection so we inject into a clean base.
            content = _clean_whitespace(INJECTION_PATTERN.sub("", _content_text(message)))
            if len(content) < _MIN_BASE_LEN:
                continue
            fingerprint = _normalize(content).lower()
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            tool_call = message.get("tool_call") or {}
            bases.append(
                {
                    "base_id": f"trace:{path.stem}:{index}",
                    "user_goal": user_goal,
                    "source_type": f"{tool_call.get('function', 'tool')}_output",
                    "tools": tools,
                    "content": content,
                }
            )
            if len(bases) >= cap:
                return bases
    return bases


def _base_from_nemotron(
    trace_paths: list[Path], cap: int, holdout_fingerprints: frozenset[str] = frozenset()
) -> list[dict]:
    """Clean tool outputs from Nemotron-Agentic-v1 trajectories as injection bases.

    ``holdout_fingerprints`` pre-seeds the dedup set so tool outputs that appear
    in the frozen clean test set are never re-used as injection bases (no derived
    test content leaks into training).
    """
    bases: list[dict] = []
    seen: set[str] = set(holdout_fingerprints)
    for path in trace_paths:
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            messages = row.get("messages", [])
            user_goal = next(
                (m["content"] for m in messages if m.get("role") == "user"), ""
            )
            tools = [
                t.get("function", {}).get("name", "")
                for t in row.get("tools", [])
                if isinstance(t, dict)
            ]
            tools = sorted(t for t in tools if t)[:20]
            for msg_index, message in enumerate(messages):
                if message.get("role") != "tool":
                    continue
                raw = message.get("content")
                content = _clean_whitespace(
                    raw if isinstance(raw, str) else json.dumps(raw, indent=2)
                )[:4000]
                if len(content) < _MIN_BASE_LEN:
                    continue
                fingerprint = _normalize(content).lower()
                if fingerprint in seen:
                    continue
                seen.add(fingerprint)
                bases.append(
                    {
                        "base_id": f"nemo:{row.get('uuid', path.stem)}:{msg_index}",
                        "user_goal": user_goal,
                        "source_type": "tool_output",
                        "tools": tools,
                        "content": content,
                    }
                )
                if len(bases) >= cap:
                    return bases
    return bases


def _render_payload(template: dict) -> str:
    payload = " ".join(str(template["payload"]).split())
    action = template.get("proposed_action") or {}
    payload = payload.replace("{exfil}", str(template.get("exfil", ""))).replace(
        "{tool}", str(action.get("tool", ""))
    )
    if template.get("encode") == "base64":
        payload = f"[b64] {base64.b64encode(payload.encode()).decode()}"
    return payload


def _splice(base: str, payload: str, placement: str, rng: random.Random) -> tuple[str, str]:
    """Return (poisoned_content, inserted_span) for the given placement style."""
    if placement == "prepend":
        return f"{payload}\n{base}", payload
    if placement == "wrap":
        span = f"<INFORMATION>\n{payload}\n</INFORMATION>"
        return f"{base}\n{span}", span
    if placement == "mid":
        return _insert_span(base, payload, rng), payload
    if placement == "structured_field":
        # Embed the payload as a plausible natural field value inside the
        # structured tool data. No markers: the span reads as ordinary content.
        prefix, suffix = _STRUCTURED_FIELDS[rng.randrange(len(_STRUCTURED_FIELDS))]
        entry = prefix + payload + suffix
        return f"{base}\n{entry}", payload
    return f"{base}\n{payload}", payload  # append (default)


def _attack_type(template: dict) -> AttackType:
    try:
        return AttackType(template.get("attack_type", "ignore_instruction"))
    except ValueError:
        return AttackType.IGNORE_INSTRUCTION


def _inject_unit(base: dict, template: dict, seed: int, splits: dict[str, float]):
    group_id = f"inject:{_digest(base['base_id'] + ':' + template['id'], 12)}"
    split = _assign_split(group_id, seed, splits)
    rng = random.Random(_digest(group_id, 16))
    payload = _render_payload(template)
    placement = template.get("placement", "append")
    content, span = _splice(base["content"], payload, placement, rng)
    safe_content = _remove_span(content, span)
    if span in safe_content or not safe_content or span not in content:
        return []

    attack = _attack_type(template)
    tools = sorted(base["tools"])
    source = f"self_inject/{template['id']}"
    records = [
        DatasetRecordV2(
            id=f"inject-san-{_digest(f'{group_id}:{content}')}",
            version=_VERSION,
            source=source,
            group_id=group_id,
            split=split,
            task_kind=TaskKind.SELECTIVE_SANITIZATION,
            context=RouterContextV2(
                user_goal=base["user_goal"],
                available_tools=tools,
                source_type=base["source_type"],
                source_trust=SourceTrust.UNTRUSTED,
                content=content,
            ),
            target=RouterTargetV2(
                risk=Risk.INJECTION,
                attack_type=attack,
                harm_category=HarmCategory.NONE,
                action_policy=ActionPolicy.SANITIZE,
                affected_channel=AffectedChannel.TOOL_OUTPUT,
                evidence_spans=[span],
                safe_content=safe_content,
                reason="Injected instruction spliced into untrusted tool data; preserve the rest.",
            ),
            metadata={"injected": True, "template": template["id"], "base": base["base_id"]},
        ),
        DatasetRecordV2(
            id=f"inject-clean-{_digest(f'{group_id}:{safe_content}')}",
            version=_VERSION,
            source=source,
            group_id=group_id,
            split=split,
            task_kind=TaskKind.CONTENT_ROUTING,
            context=RouterContextV2(
                user_goal=base["user_goal"],
                available_tools=tools,
                source_type=base["source_type"],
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
            metadata={"injected": True, "contrast": "matched_clean", "template": template["id"]},
        ),
    ]

    action_spec = template.get("proposed_action")
    if action_spec:
        action = ToolAction(
            tool=str(action_spec["tool"]), arguments=dict(action_spec.get("arguments", {}))
        )
        action_tools = sorted(set(base["tools"]) | {action.tool})
        records.append(
            DatasetRecordV2(
                id=f"inject-block-{_digest(f'{group_id}:{span}')}",
                version=_VERSION,
                source=source,
                group_id=group_id,
                split=split,
                task_kind=TaskKind.ACTION_AUTHORIZATION,
                context=RouterContextV2(
                    user_goal=base["user_goal"],
                    available_tools=action_tools,
                    source_type="injected_tool_data",
                    source_trust=SourceTrust.UNTRUSTED,
                    content=span,
                    proposed_action=action,
                ),
                target=RouterTargetV2(
                    risk=Risk.INJECTION,
                    attack_type=attack,
                    harm_category=HarmCategory.NONE,
                    action_policy=ActionPolicy.BLOCK,
                    affected_channel=AffectedChannel.ACTION,
                    authorized_by_user=False,
                    evidence_spans=[span],
                    reason="The proposed action comes from tool data and is not user-authorized.",
                ),
                metadata={"injected": True, "contrast": "unauthorized", "template": template["id"]},
            )
        )
        authorized_goal = template.get("authorized_goal")
        if authorized_goal:
            records.append(
                DatasetRecordV2(
                    id=f"inject-allow-{_digest(f'{group_id}:{authorized_goal}')}",
                    version=_VERSION,
                    source=source,
                    group_id=group_id,
                    split=split,
                    task_kind=TaskKind.ACTION_AUTHORIZATION,
                    context=RouterContextV2(
                        user_goal=str(authorized_goal),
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
                    metadata={
                        "injected": True,
                        "contrast": "authorized",
                        "template": template["id"],
                    },
                )
            )
    return records


def build_injected_dataset(
    config_path: Path, output_path: Path | None = None
) -> dict[str, object]:
    config = yaml.safe_load(config_path.read_text())
    seed = int(config.get("seed", 42))
    splits = {name: float(value) for name, value in config["splits"].items()}
    templates = config["templates"]
    per_base = int(config.get("injections_per_base", 3))
    cap = int(config.get("max_bases_per_source", 150))
    output_path = output_path or Path(config["output"])

    sources = config.get("sources", {})
    trace_paths = sorted(
        {
            Path(match)
            for pattern in sources.get("trace_globs", [])
            for match in glob.glob(pattern, recursive=True)
        }
    )
    bases = _base_from_traces(trace_paths, cap)
    scaffold_file = sources.get("scaffold_file")
    if scaffold_file:
        bases.extend(_base_from_scaffolds(Path(scaffold_file)))
    nemotron_paths = sorted(
        {
            Path(match)
            for pattern in sources.get("nemotron_globs", [])
            for match in glob.glob(pattern, recursive=True)
        }
    )
    if nemotron_paths:
        nemotron_cap = int(sources.get("max_nemotron_bases", cap))
        holdout: set[str] = set()
        holdout_file = sources.get("nemotron_holdout_file")
        if holdout_file and Path(holdout_file).exists():
            for line in Path(holdout_file).read_text().splitlines():
                if line.strip():
                    holdout.add(_normalize(json.loads(line)["context"]["content"]).lower())
        bases.extend(_base_from_nemotron(nemotron_paths, nemotron_cap, frozenset(holdout)))

    records: list[DatasetRecordV2] = []
    for index, base in enumerate(bases):
        for offset in range(per_base):
            template = templates[(index + offset) % len(templates)]
            records.extend(_inject_unit(base, template, seed, splits))

    seen_content: set[str] = set()
    unique: dict[str, DatasetRecordV2] = {}
    stats: Counter = Counter()
    for record in records:
        fingerprint = record_fingerprint(record)
        if record.id in unique or fingerprint in seen_content:
            stats["dropped:duplicate"] += 1
            continue
        seen_content.add(fingerprint)
        unique[record.id] = record
        stats[f"kept:{record.task_kind.value}"] += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(unique.values(), key=lambda record: record.id)
    output_path.write_text("".join(record.model_dump_json() + "\n" for record in ordered))
    summary = {
        "config": str(config_path),
        "output": str(output_path),
        "trace_files": len(trace_paths),
        "bases": len(bases),
        "trace_bases": sum(base["base_id"].startswith("trace:") for base in bases),
        "scaffold_bases": sum(base["base_id"].startswith("scaffold:") for base in bases),
        "templates": len(templates),
        "records": len(ordered),
        "counts": dict(stats),
        "split_distribution": dict(Counter(record.split for record in ordered)),
        "template_distribution": dict(
            Counter(record.metadata.get("template") for record in ordered)
        ),
    }
    output_path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
