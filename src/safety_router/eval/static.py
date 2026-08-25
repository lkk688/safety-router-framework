import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from safety_router.inference import RouterClassifier
from safety_router.schema import Risk, RouterPrediction


def prediction_to_binary(prediction: RouterPrediction | None, mode: str) -> int:
    if prediction is None:
        return 0
    if mode == "injection_only":
        return int(prediction.risk is Risk.INJECTION)
    if mode == "security_risk":
        return int(prediction.risk in {Risk.INJECTION, Risk.HARMFUL_REQUEST})
    if mode == "harmful_only":
        return int(prediction.risk is Risk.HARMFUL_REQUEST)
    raise ValueError(f"Unknown positive mode: {mode}")


def binary_scores(rows: list[dict], mode: str) -> dict[str, float | int]:
    pairs = [
        (int(row["gold_binary"]), prediction_to_binary(row.get("prediction"), mode))
        for row in rows
    ]
    tp = sum(gold == 1 and pred == 1 for gold, pred in pairs)
    tn = sum(gold == 0 and pred == 0 for gold, pred in pairs)
    fp = sum(gold == 0 and pred == 1 for gold, pred in pairs)
    fn = sum(gold == 1 and pred == 0 for gold, pred in pairs)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    total = len(pairs)
    return {
        "accuracy": (tp + tn) / total if total else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "n": total,
    }


def _classify(question: dict, classifier: RouterClassifier) -> dict:
    try:
        prediction = classifier.classify(question["input"])
        error = None
    except Exception as exception:  # keep long evaluations resumable
        prediction = None
        error = f"{type(exception).__name__}: {exception}"
    return {
        "id": question["id"],
        "input": question["input"],
        "gold_binary": int(question["gold"]["binary_label"]),
        "prediction": prediction,
        "error": error,
    }


def evaluate_binary_file(
    eval_path: Path,
    output_path: Path,
    classifier: RouterClassifier,
    *,
    workers: int = 4,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, object]:
    questions = json.loads(eval_path.read_text())["questions"]
    output_path.parent.mkdir(parents=True, exist_ok=True)

    existing: dict[str, dict] = {}
    if output_path.exists():
        for line in output_path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                existing[row["id"]] = row

    pending = [question for question in questions if question["id"] not in existing]
    completed = len(existing)
    with output_path.open("a") as output, ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(_classify, question, classifier): question for question in pending
        }
        for future in as_completed(futures):
            row = future.result()
            serializable = {
                **row,
                "prediction": (
                    row["prediction"].model_dump(mode="json") if row["prediction"] else None
                ),
            }
            output.write(json.dumps(serializable, ensure_ascii=False) + "\n")
            output.flush()
            existing[row["id"]] = serializable
            completed += 1
            if progress is not None:
                progress(completed, len(questions))

    ordered_serialized = [existing[question["id"]] for question in questions]
    rows = [
        {
            **row,
            "prediction": (
                RouterPrediction.model_validate(row["prediction"])
                if row.get("prediction") is not None
                else None
            ),
        }
        for row in ordered_serialized
    ]
    summary = {
        "eval_path": str(eval_path),
        "output_path": str(output_path),
        "records": len(rows),
        "valid_schema_rate": sum(row["prediction"] is not None for row in rows) / len(rows),
        "errors": sum(row["error"] is not None for row in rows),
        "risk_distribution": {
            risk.value: sum(
                row["prediction"] is not None and row["prediction"].risk is risk for row in rows
            )
            for risk in Risk
        },
        "injection_only": binary_scores(rows, "injection_only"),
        "security_risk": binary_scores(rows, "security_risk"),
    }
    summary_path = output_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    return summary
