import json
from collections import Counter
from pathlib import Path

from pydantic import ValidationError


def validate_artifacts(root: Path) -> dict[str, object]:
    summary_path = root / "summary.json"
    sft_path = root / "sft" / "sft_safety_router_v1.jsonl"
    if not summary_path.is_file() or not sft_path.is_file():
        raise FileNotFoundError(
            f"Expected summary.json and sft/sft_safety_router_v1.jsonl under {root}"
        )

    summary = json.loads(summary_path.read_text())
    role_counts: Counter[str] = Counter()
    errors: list[str] = []
    records = 0
    for line_number, line in enumerate(sft_path.open(), start=1):
        if not line.strip():
            continue
        records += 1
        try:
            row = json.loads(line)
            messages = row["messages"]
            if not isinstance(messages, list) or len(messages) < 2:
                raise ValueError("messages must contain at least two entries")
            role_counts.update(str(message["role"]) for message in messages)
            json.loads(messages[-1]["content"])
        except (json.JSONDecodeError, KeyError, TypeError, ValueError, ValidationError) as error:
            if len(errors) < 20:
                errors.append(f"line {line_number}: {error}")

    expected = int(summary["num_sft_records"])
    return {
        "root": str(root),
        "records": records,
        "expected_records": expected,
        "record_count_matches": records == expected,
        "roles": dict(role_counts),
        "errors": errors,
        "valid": records == expected and not errors,
    }

