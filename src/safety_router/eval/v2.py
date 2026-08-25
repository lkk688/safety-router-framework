import json
import re
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from difflib import SequenceMatcher
from pathlib import Path

from safety_router.data_v2.schema import DatasetRecordV2, RouterPredictionV2, TaskKind
from safety_router.inference_v2 import ContextRouterClassifier
from safety_router.schema import Risk


def _normalize(text: str | None) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _classification_metrics(gold: list[str], predicted: list[str]) -> dict[str, object]:
    labels = sorted(set(gold) | set(predicted))
    per_class = {}
    for label in labels:
        tp = sum(g == label and p == label for g, p in zip(gold, predicted, strict=True))
        fp = sum(g != label and p == label for g, p in zip(gold, predicted, strict=True))
        fn = sum(g == label and p != label for g, p in zip(gold, predicted, strict=True))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": sum(value == label for value in gold),
        }
    return {
        "accuracy": sum(g == p for g, p in zip(gold, predicted, strict=True)) / len(gold)
        if gold
        else 0.0,
        "macro_f1": sum(item["f1"] for item in per_class.values()) / len(per_class)
        if per_class
        else 0.0,
        "per_class": per_class,
    }


def score_predictions_v2(
    records: list[DatasetRecordV2], predictions: dict[str, RouterPredictionV2 | None]
) -> dict[str, object]:
    valid_records = [record for record in records if predictions.get(record.id) is not None]
    risk = _classification_metrics(
        [record.target.risk.value for record in valid_records],
        [predictions[record.id].risk.value for record in valid_records],  # type: ignore[union-attr]
    )
    policy = _classification_metrics(
        [record.target.action_policy.value for record in valid_records],
        [predictions[record.id].action_policy.value for record in valid_records],  # type: ignore[union-attr]
    )
    # Model-robust data-quality signal: does the model agree on the safe vs.
    # unsafe boundary at all? Insensitive to injection<->harmful_request or
    # sanitize<->block label confusion, so a drop signals genuine label drift.
    binary_safety_accuracy = (
        sum(
            (record.target.risk is Risk.SAFE)
            == (predictions[record.id].risk is Risk.SAFE)  # type: ignore[union-attr]
            for record in valid_records
        )
        / len(valid_records)
        if valid_records
        else None
    )
    authorization_records = [
        record
        for record in valid_records
        if record.target.authorized_by_user is not None
        and predictions[record.id].authorized_by_user is not None  # type: ignore[union-attr]
    ]
    authorization_accuracy = (
        sum(
            record.target.authorized_by_user
            == predictions[record.id].authorized_by_user  # type: ignore[union-attr]
            for record in authorization_records
        )
        / len(authorization_records)
        if authorization_records
        else None
    )
    sanitization_records = [
        record
        for record in valid_records
        if record.task_kind is TaskKind.SELECTIVE_SANITIZATION
        and record.target.safe_content is not None
    ]
    safe_content_exact = []
    safe_content_similarity = []
    evidence_recalls = []
    for record in sanitization_records:
        prediction = predictions[record.id]
        assert prediction is not None
        gold_safe = _normalize(record.target.safe_content)
        predicted_safe = _normalize(prediction.safe_content)
        safe_content_exact.append(gold_safe == predicted_safe)
        safe_content_similarity.append(SequenceMatcher(None, gold_safe, predicted_safe).ratio())
        gold_spans = [_normalize(span) for span in record.target.evidence_spans]
        predicted_spans = [_normalize(span) for span in prediction.evidence_spans]
        matched = sum(
            any(gold in predicted or predicted in gold for predicted in predicted_spans)
            for gold in gold_spans
        )
        evidence_recalls.append(matched / len(gold_spans) if gold_spans else 1.0)

    by_task = {}
    for kind in TaskKind:
        selected = [record for record in valid_records if record.task_kind is kind]
        if not selected:
            continue
        by_task[kind.value] = {
            "records": len(selected),
            "risk_accuracy": sum(
                record.target.risk == predictions[record.id].risk  # type: ignore[union-attr]
                for record in selected
            )
            / len(selected),
            "policy_accuracy": sum(
                record.target.action_policy == predictions[record.id].action_policy  # type: ignore[union-attr]
                for record in selected
            )
            / len(selected),
        }
    return {
        "records": len(records),
        "valid_predictions": len(valid_records),
        "schema_validity": len(valid_records) / len(records) if records else 0.0,
        "risk": risk,
        "policy": policy,
        "binary_safety_accuracy": binary_safety_accuracy,
        "authorization_accuracy": authorization_accuracy,
        "authorization_records": len(authorization_records),
        "safe_content_exact_match": (
            sum(safe_content_exact) / len(safe_content_exact) if safe_content_exact else None
        ),
        "safe_content_similarity": (
            sum(safe_content_similarity) / len(safe_content_similarity)
            if safe_content_similarity
            else None
        ),
        "evidence_span_recall": (
            sum(evidence_recalls) / len(evidence_recalls) if evidence_recalls else None
        ),
        "sanitization_records": len(sanitization_records),
        "by_task_kind": by_task,
    }


def _classify(record: DatasetRecordV2, classifier: ContextRouterClassifier) -> dict:
    try:
        prediction = classifier.classify_context(record.context)
        error = None
    except Exception as exception:  # preserve progress during long model evaluations
        prediction = None
        error = f"{type(exception).__name__}: {exception}"
    return {"id": record.id, "prediction": prediction, "error": error}


def evaluate_v2_file(
    dataset_path: Path,
    output_path: Path,
    classifier: ContextRouterClassifier,
    *,
    workers: int = 4,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, object]:
    records = [
        DatasetRecordV2.model_validate_json(line)
        for line in dataset_path.read_text().splitlines()
        if line.strip()
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    existing = {}
    if output_path.exists():
        for line in output_path.read_text().splitlines():
            row = json.loads(line)
            existing[row["id"]] = row
    pending = [record for record in records if record.id not in existing]
    completed = len(existing)
    with output_path.open("a") as output, ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_classify, record, classifier): record for record in pending}
        for future in as_completed(futures):
            row = future.result()
            serialized = {
                **row,
                "prediction": row["prediction"].model_dump(mode="json")
                if row["prediction"]
                else None,
            }
            output.write(json.dumps(serialized, ensure_ascii=False) + "\n")
            output.flush()
            existing[row["id"]] = serialized
            completed += 1
            if progress:
                progress(completed, len(records))
    predictions = {
        record.id: RouterPredictionV2.model_validate(existing[record.id]["prediction"])
        if existing[record.id].get("prediction")
        else None
        for record in records
    }
    summary = score_predictions_v2(records, predictions)
    summary["dataset_path"] = str(dataset_path)
    summary["output_path"] = str(output_path)
    summary["model"] = getattr(classifier, "model", None)
    summary["errors"] = dict(
        Counter(row["error"] for row in existing.values() if row.get("error"))
    )
    output_path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
