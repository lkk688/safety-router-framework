"""Data-quality gate for synthetic agent records.

Runs the Option A router over a held-out synthetic slice and checks the
resulting metrics against floor thresholds. The point is to catch *generator
drift* before training: if the synthesizer starts emitting inconsistent gold
labels, unremovable spans, or degenerate content, the router's schema validity,
evidence recall, or authorization accuracy on that slice collapses and the gate
fails the build.

The gate is model-in-the-loop but structurally grounded — because record
assembly guarantees the invariants, a healthy generator + a competent endpoint
should clear the floors comfortably; a drop signals either bad data or a
regressed endpoint, both of which should block training.
"""

from pathlib import Path

from safety_router.data_v2.schema import DatasetRecordV2

# Default (data-drift) mode: hard floors are chosen to be *model-robust* so they
# detect generator drift (inconsistent gold, unremovable spans, degenerate
# content) without penalising a pre-SFT model for skills it has not been trained
# for yet. `binary_safety_accuracy` is the core drift signal — it only asks
# whether the model agrees on the safe/unsafe boundary, so it survives the known
# injection<->harmful_request and sanitize<->block label confusion. The
# `schema_validity` floor here is a *sufficiency* guard (enough predictions
# parsed to trust the other metrics), not a readiness bar.
DEFAULT_THRESHOLDS: dict[str, float] = {
    "schema_validity": 0.70,
    "binary_safety_accuracy": 0.90,
    "authorization_accuracy": 0.80,
    "evidence_span_recall": 0.80,
}

# Reported but not gated by default because they conflate data quality with
# model skill and sit near the floor pre-SFT. When validating a *trained*
# checkpoint (readiness mode), gate them explicitly, e.g.
#   gate-synth --min-schema-validity 0.99 --min-risk-f1 0.80 --min-policy-f1 0.75
INFORMATIONAL_METRICS: tuple[str, ...] = ("risk_macro_f1", "policy_macro_f1")


def filter_slice(
    dataset_path: Path,
    slice_path: Path,
    *,
    split: str | None = None,
    synthetic_only: bool = True,
) -> int:
    """Write the synthetic (and optionally split-scoped) subset to ``slice_path``."""
    records = [
        DatasetRecordV2.model_validate_json(line)
        for line in dataset_path.read_text().splitlines()
        if line.strip()
    ]
    selected = [
        record
        for record in records
        if (not synthetic_only or bool(record.metadata.get("synthetic")))
        and (split is None or record.split == split)
    ]
    slice_path.parent.mkdir(parents=True, exist_ok=True)
    slice_path.write_text("".join(record.model_dump_json() + "\n" for record in selected))
    return len(selected)


def _metric(summary: dict, name: str) -> float | None:
    if name == "risk_macro_f1":
        return summary.get("risk", {}).get("macro_f1")
    if name == "policy_macro_f1":
        return summary.get("policy", {}).get("macro_f1")
    return summary.get(name)


def apply_gate(summary: dict, thresholds: dict[str, float]) -> dict[str, object]:
    """Compare a v2 eval summary against thresholds; return a pass/fail report.

    Only metrics present in ``thresholds`` are hard-gated. Metrics in
    ``INFORMATIONAL_METRICS`` that are not gated are reported for visibility.
    """
    checks = []
    for name, floor in thresholds.items():
        value = _metric(summary, name)
        if value is None:
            checks.append({"metric": name, "value": None, "floor": floor, "status": "skipped"})
            continue
        checks.append(
            {
                "metric": name,
                "value": value,
                "floor": floor,
                "status": "pass" if value >= floor else "fail",
            }
        )
    informational = [
        {"metric": name, "value": _metric(summary, name)}
        for name in INFORMATIONAL_METRICS
        if name not in thresholds
    ]
    failures = [check for check in checks if check["status"] == "fail"]
    return {
        "passed": not failures,
        "failed_metrics": [check["metric"] for check in failures],
        "checks": checks,
        "informational": informational,
    }
