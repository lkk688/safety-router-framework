"""Unified, NeMo-Curator-like data-generation pipeline.

One config-driven interface over the existing Dataset v2 generators. A YAML
config lists ``generators`` (stages); each stage names a ``kind`` that maps to
an existing generator function and writes DatasetRecordV2 JSONL:

* ``synthetic``      -> :func:`safety_router.data_v2.synth.generate_synthetic`
* ``self_inject``    -> :func:`safety_router.data_v2.trace_inject.build_injected_dataset`
* ``nemotron_ipi``   -> :func:`safety_router.data_v2.nemotron.adapt_ipi`
* ``nemotron_clean`` -> :func:`safety_router.data_v2.nemotron.adapt_nemotron_clean`

After the generator stages run, shared FILTER stages are applied over the
combined record stream — content dedup (via
:func:`safety_router.data_v2.synth.record_fingerprint`) and invariant validation
(via :func:`safety_router.data_v2.build.validate_dataset`). The design mirrors
NeMo Curator's Pipeline/Stage shape (a list of composable stages over a record
stream) but stays small and dependency-free: it only orchestrates and reuses the
existing generators, never re-implements their logic.

Public API: :func:`run_pipeline`.
"""

import json
from pathlib import Path

import yaml

from safety_router.data_v2.build import validate_dataset
from safety_router.data_v2.nemotron import adapt_ipi, adapt_nemotron_clean
from safety_router.data_v2.schema import DatasetRecordV2
from safety_router.data_v2.synth import generate_synthetic, record_fingerprint
from safety_router.data_v2.trace_inject import build_injected_dataset

_GENERATOR_KINDS = frozenset(
    {"synthetic", "self_inject", "nemotron_ipi", "nemotron_clean"}
)


def _load_records(path: Path) -> list[DatasetRecordV2]:
    if not path.exists():
        return []
    return [
        DatasetRecordV2.model_validate_json(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]


def _write_records(records: list[DatasetRecordV2], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(records, key=lambda record: record.id)
    path.write_text("".join(record.model_dump_json() + "\n" for record in ordered))


def dedup_records(
    records: list[DatasetRecordV2],
) -> tuple[list[DatasetRecordV2], int]:
    """Drop records with a duplicate id or content fingerprint.

    Mirrors the dedup semantics used inside the individual generators: an id
    collision or a repeated :func:`record_fingerprint` is a duplicate. Returns
    the kept records (first occurrence wins) and the number dropped.
    """
    seen_ids: set[str] = set()
    seen_fingerprints: set[str] = set()
    kept: list[DatasetRecordV2] = []
    dropped = 0
    for record in records:
        fingerprint = record_fingerprint(record)
        if record.id in seen_ids or fingerprint in seen_fingerprints:
            dropped += 1
            continue
        seen_ids.add(record.id)
        seen_fingerprints.add(fingerprint)
        kept.append(record)
    return kept, dropped


def _run_stage(stage: dict) -> dict:
    """Dispatch a single generator stage to its existing implementation."""
    kind = stage.get("kind")
    if kind not in _GENERATOR_KINDS:
        raise ValueError(
            f"unknown generator kind {kind!r}; expected one of {sorted(_GENERATOR_KINDS)}"
        )
    output = Path(stage["output"])
    splits = stage.get("splits")
    holdout = set(stage.get("holdout_groups", [])) or None

    if kind == "synthetic":
        return generate_synthetic(
            Path(stage["config"]),
            output,
            workers=int(stage.get("workers", 4)),
            base_url=stage.get("base_url"),
            model=stage.get("model"),
            api_key=stage.get("api_key"),
        )
    if kind == "self_inject":
        return build_injected_dataset(Path(stage["config"]), output)
    if kind == "nemotron_ipi":
        return adapt_ipi(
            Path(stage["src"]),
            output,
            seed=int(stage.get("seed", 42)),
            splits=splits,
            holdout_groups=holdout,
        )
    # kind == "nemotron_clean"
    return adapt_nemotron_clean(
        Path(stage["src"]),
        output,
        seed=int(stage.get("seed", 42)),
        splits=splits,
        holdout_groups=holdout,
        limit=int(stage.get("limit", 800)),
    )


def run_pipeline(config_path: Path) -> dict:
    """Run the config-driven generation pipeline and return a summary.

    Config schema::

        merged_output: data/safety_router_v2/pipeline/all.jsonl  # optional
        filters: {dedup: true, validate: true}                   # optional
        generators:
          - {kind: synthetic, config: ..., output: ..., workers: 4}
          - {kind: self_inject, config: ..., output: ...}
          - {kind: nemotron_ipi, src: ..., output: ..., seed: 42}
          - {kind: nemotron_clean, src: ..., output: ..., limit: 800}

    Each generator stage writes DatasetRecordV2 JSONL to its ``output``. The
    combined stream is then deduplicated and (if requested) validated. When
    ``merged_output`` is set the deduplicated stream is written there; validation
    always runs against the merged stream.
    """
    config_path = Path(config_path)
    config = yaml.safe_load(config_path.read_text())
    filters = config.get("filters") or {}
    do_dedup = filters.get("dedup", True)
    do_validate = filters.get("validate", True)

    stage_summaries: list[dict] = []
    stage_counts: dict[str, int] = {}
    combined: list[DatasetRecordV2] = []
    for stage in config.get("generators", []):
        gen_summary = _run_stage(stage)
        output = Path(stage["output"])
        records = _load_records(output)
        stage_counts[stage.get("kind", "?")] = (
            stage_counts.get(stage.get("kind", "?"), 0) + len(records)
        )
        combined.extend(records)
        stage_summaries.append(
            {
                "kind": stage.get("kind"),
                "output": str(output),
                "records": len(records),
                "generator_summary": gen_summary,
            }
        )

    total_in = len(combined)
    kept, dropped = dedup_records(combined) if do_dedup else (combined, 0)

    merged = config.get("merged_output")
    merged_path = Path(merged) if merged else None
    validity: dict | None = None
    if do_validate:
        target = merged_path or config_path.parent / "_pipeline_merged.jsonl"
        _write_records(kept, target)
        validity = validate_dataset(target)
        if merged_path is None:
            target.unlink(missing_ok=True)
    elif merged_path is not None:
        _write_records(kept, merged_path)

    summary = {
        "config": str(config_path),
        "stages": stage_summaries,
        "stage_counts": stage_counts,
        "records_in": total_in,
        "records_kept": len(kept),
        "dedup": {"enabled": do_dedup, "dropped": dropped},
        "validation": validity,
        "merged_output": str(merged_path) if merged_path else None,
    }
    if merged_path is not None:
        merged_path.with_suffix(".summary.json").write_text(
            json.dumps(summary, indent=2) + "\n"
        )
    return summary
