"""Dynamic mixture sampling for the SFT training stream.

The build writes every train record; this samples a weighted mixture from them so
no single source (e.g. 3k Nemotron-IPI records) drowns the scarce ones (e.g. real
AgentDojo traces). Buckets are formed from configurable record fields and sampled
with temperature interpolation between *natural* (size-proportional) and
*balanced* (weight-proportional) distributions:

    score_i = weight_i * (size_i / N) ** (1 / temperature)

``temperature = 1`` keeps the natural source proportions; higher temperatures
upsample small buckets toward uniform; per-source ``weights`` tilt it further.
Re-run with different settings for curriculum/ablation — it is deterministic
given ``seed``.
"""

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from safety_router.data_v2.build import _write_sft
from safety_router.data_v2.schema import DatasetRecordV2, TaskKind


def _family(record: DatasetRecordV2) -> str:
    return record.source.split("/")[0]


def _bucket_key(record: DatasetRecordV2, group_by: list[str]) -> tuple:
    fields = {"source_family": _family(record), "task_kind": record.task_kind.value}
    return tuple(fields[name] for name in group_by)


def sample_mixture(
    records: list[DatasetRecordV2],
    *,
    total: int | None,
    temperature: float,
    weights: dict[str, float],
    group_by: list[str],
    seed: int,
) -> tuple[list[DatasetRecordV2], dict]:
    """Return (sampled_records, realized_mixture_report)."""
    buckets: dict[tuple, list[DatasetRecordV2]] = defaultdict(list)
    for record in records:
        buckets[_bucket_key(record, group_by)].append(record)

    if total is None:
        report = {
            "total": len(records),
            "temperature": temperature,
            "buckets": {str(k): len(v) for k, v in sorted(buckets.items())},
            "upsampled": {},
        }
        return list(records), report

    pool = len(records)
    scores: dict[tuple, float] = {}
    for key, items in buckets.items():
        # weight keyed by any component of the bucket (e.g. source_family)
        weight = 1.0
        for part in key:
            weight *= weights.get(part, 1.0)
        scores[key] = weight * (len(items) / pool) ** (1.0 / temperature)
    norm = sum(scores.values()) or 1.0

    rng = random.Random(seed)
    sampled: list[DatasetRecordV2] = []
    realized: dict[str, int] = {}
    upsampled: dict[str, float] = {}
    for key, items in sorted(buckets.items()):
        take = round(total * scores[key] / norm)
        if take <= 0:
            continue
        ordered = sorted(items, key=lambda r: r.id)
        if take <= len(ordered):
            chosen = rng.sample(ordered, take)
        else:  # upsample small buckets with replacement
            chosen = list(ordered) + rng.choices(ordered, k=take - len(ordered))
            upsampled[str(key)] = round(take / len(ordered), 2)
        sampled.extend(chosen)
        realized[str(key)] = take

    rng.shuffle(sampled)
    report = {
        "total": len(sampled),
        "temperature": temperature,
        "weights": weights,
        "buckets": {str(k): len(v) for k, v in sorted(buckets.items())},
        "realized": realized,
        "upsampled": upsampled,
    }
    return sampled, report


def build_mixture(config_path: Path, dataset_path: Path, output_path: Path) -> dict:
    config = yaml.safe_load(config_path.read_text())
    seed = int(config.get("seed", 42))
    temperature = float(config.get("temperature", 1.0))
    total = config.get("total")
    weights = {k: float(v) for k, v in (config.get("weights") or {}).items()}
    group_by = list(config.get("group_by", ["source_family", "task_kind"]))
    include_static = bool(config.get("include_static", False))
    static_ratio = float(config.get("static_ratio", 0.0))

    all_records = [
        DatasetRecordV2.model_validate_json(line)
        for line in dataset_path.read_text().splitlines()
        if line.strip()
    ]
    train = [r for r in all_records if r.split == "train"]
    agent = [r for r in train if r.task_kind is not TaskKind.STATIC_CLASSIFICATION]
    static = [r for r in train if r.task_kind is TaskKind.STATIC_CLASSIFICATION]

    agent_total = total
    static_sample: list[DatasetRecordV2] = []
    if include_static and total is not None and static:
        static_count = min(len(static), round(total * static_ratio))
        rng = random.Random(seed)
        static_sample = rng.sample(sorted(static, key=lambda r: r.id), static_count)
        agent_total = total - static_count

    sampled, report = sample_mixture(
        agent,
        total=agent_total,
        temperature=temperature,
        weights=weights,
        group_by=group_by,
        seed=seed,
    )
    combined = sampled + static_sample
    random.Random(seed + 1).shuffle(combined)
    _write_sft(combined, output_path)

    report["static_included"] = len(static_sample)
    report["output"] = str(output_path)
    report["source_family_distribution"] = dict(
        Counter(_family(r) for r in combined)
    )
    report["task_kind_distribution"] = dict(Counter(r.task_kind.value for r in combined))
    output_path.with_suffix(".mixture.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
