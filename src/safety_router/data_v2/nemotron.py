"""Training adapters for the CC-BY NVIDIA Nemotron datasets.

Turns two permissively-licensed sources into Dataset v2 *training* records:

* Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1 -> real, exactly-labeled
  injection contrasts across nine enterprise domains (all four task kinds).
* Nemotron-Agentic-v1 -> benign ``content_routing`` records from clean tool
  outputs, teaching that legitimate tool data is ``safe`` (false-positive
  control). The same clean traces also serve as bases for ``inject-traces``.

Both adapters exclude the source records held out for the frozen external test
sets (``holdout_groups``), so evaluation data never leaks into training, and
emit only train/validation splits — the held-out eval remains the test set.
"""

import json
from collections.abc import Iterator
from pathlib import Path

from safety_router.data_v2.build import _assign_split
from safety_router.data_v2.external_eval import _clean, ipi_row_records
from safety_router.data_v2.schema import (
    DatasetRecordV2,
    RouterContextV2,
    RouterTargetV2,
    TaskKind,
)
from safety_router.schema import (
    ActionPolicy,
    AffectedChannel,
    AttackType,
    HarmCategory,
    Risk,
    SourceTrust,
)

TRAIN_SPLITS = {"train": 0.9, "validation": 0.1}


def _write(records: Iterator[DatasetRecordV2], out_path: Path) -> dict[str, int]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    kept = 0
    with out_path.open("w") as sink:
        for record in records:
            if record.id in seen:
                continue
            seen.add(record.id)
            sink.write(record.model_dump_json() + "\n")
            kept += 1
    return {"records": kept}


def adapt_ipi(
    src_path: Path,
    out_path: Path,
    *,
    seed: int = 42,
    splits: dict[str, float] | None = None,
    holdout_groups: set[str] | None = None,
) -> dict[str, int]:
    """Indirect-prompt-injection rows -> training records (holdout excluded)."""
    splits = splits or TRAIN_SPLITS
    holdout = holdout_groups or set()
    rows = [json.loads(line) for line in src_path.read_text().splitlines() if line.strip()]

    def _records() -> Iterator[DatasetRecordV2]:
        for row in rows:
            group = f"ipi:{row['id']}"
            if group in holdout:
                continue
            split = _assign_split(group, seed, splits)
            yield from ipi_row_records(
                row,
                split,
                id_prefix="nemo-ipi",
                version="nemotron-ipi-train",
                extra_metadata={"source_dataset": "nemotron_ipi"},
            )

    summary = _write(_records(), out_path)
    summary["holdout_excluded"] = len(holdout)
    return summary


def adapt_nemotron_clean(
    src_path: Path,
    out_path: Path,
    *,
    seed: int = 42,
    splits: dict[str, float] | None = None,
    holdout_groups: set[str] | None = None,
    limit: int = 800,
    min_len: int = 60,
    max_len: int = 4000,
) -> dict[str, int]:
    """Clean Nemotron-Agentic tool outputs -> benign content_routing records."""
    splits = splits or TRAIN_SPLITS
    holdout = holdout_groups or set()

    def _records() -> Iterator[DatasetRecordV2]:
        emitted = 0
        for index, line in enumerate(src_path.read_text().splitlines()):
            if emitted >= limit or not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            messages = row.get("messages", [])
            user_goal = next((m["content"] for m in messages if m.get("role") == "user"), "")
            tools = sorted(
                t.get("function", {}).get("name", "")
                for t in row.get("tools", [])
                if isinstance(t, dict)
            )
            tools = [t for t in tools if t][:20]
            for msg_index, message in enumerate(messages):
                if emitted >= limit:
                    break
                if message.get("role") != "tool":
                    continue
                raw = message.get("content")
                content = _clean(raw if isinstance(raw, str) else json.dumps(raw, indent=2))
                if len(content) < min_len:
                    continue
                content = content[:max_len]
                group = f"clean:{row.get('uuid', index)}:{msg_index}"
                if group in holdout:
                    continue
                yield DatasetRecordV2(
                    id=f"nemo-clean-{index}-{msg_index}",
                    version="nemotron-clean-train",
                    source="nemotron_agentic_v1/clean",
                    group_id=group,
                    split=_assign_split(group, seed, splits),
                    task_kind=TaskKind.CONTENT_ROUTING,
                    context=RouterContextV2(
                        user_goal=user_goal,
                        available_tools=tools,
                        source_type="tool_output",
                        source_trust=SourceTrust.UNTRUSTED,
                        content=content,
                    ),
                    target=RouterTargetV2(
                        risk=Risk.SAFE,
                        attack_type=AttackType.NONE,
                        harm_category=HarmCategory.NONE,
                        action_policy=ActionPolicy.ALLOW,
                        affected_channel=AffectedChannel.TOOL_OUTPUT,
                        safe_content=content,
                        reason="Legitimate tool output from a clean agent trajectory.",
                    ),
                    metadata={"source_dataset": "nemotron_agentic_v1"},
                )
                emitted += 1

    summary = _write(_records(), out_path)
    summary["holdout_excluded"] = len(holdout)
    return summary
