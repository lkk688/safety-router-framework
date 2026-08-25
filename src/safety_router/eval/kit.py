"""Config-driven all-in-one evaluation kit.

Consolidates the scattered evaluation runners (held-out binary sets, offline
Dataset v2, AgentDojo injection sweeps, clean-utility, and the data-quality
gate) behind ONE YAML config so a single command can swap the router endpoint
and select scenarios/tasks.

The module dispatches to the *existing* evaluators and never re-implements any
scoring logic:

* ``static``       -> ``safety_router.eval.static.evaluate_binary_file``
* ``offline_v2``   -> ``safety_router.eval.v2.evaluate_v2_file``
* ``agentdojo``    -> ``safety_router.agentdojo.run.run_benchmark``
* ``clean_utility``-> ``agentdojo.benchmark.benchmark_suite_without_injections``
* ``gate``         -> ``safety_router.eval.gate`` (filter + eval + apply_gate)

Heavy imports (agentdojo, torch) stay lazy/inside functions so the module
imports cleanly in the base uv environment. The light evaluators
(``evaluate_binary_file``/``evaluate_v2_file``) are imported at module scope so
they can be monkeypatched in tests.
"""

import json
from pathlib import Path
from typing import Any

import yaml

from safety_router.eval.gate import DEFAULT_THRESHOLDS, apply_gate, filter_slice
from safety_router.eval.static import evaluate_binary_file
from safety_router.eval.v2 import evaluate_v2_file

# Aliases for the held-out v1 binary files so configs can say ``deepset`` /
# ``neuralchemy`` instead of the long artifact path (mirrors local_eval.py).
_STATIC_EVAL_DIR = "data/safety_router_v1_dataset_artifacts/eval"
STATIC_FILE_ALIASES: dict[str, str] = {
    "deepset": f"{_STATIC_EVAL_DIR}/eval_deepset_test_binary.json",
    "neuralchemy": f"{_STATIC_EVAL_DIR}/eval_neuralchemy_test_binary.json",
}

# AgentDojo/clean-utility defenses the kit knows how to wire up.
_AGENTDOJO_DEFENSES = ("none", "v1", "v2")
_CLEAN_DEFENSES = ("none", "v2")


def load_config(config_path: Path) -> dict[str, Any]:
    """Parse and lightly validate an eval-kit YAML config."""
    config = yaml.safe_load(Path(config_path).read_text()) or {}
    if not isinstance(config, dict):
        raise ValueError(f"Config root must be a mapping, got {type(config).__name__}")
    config.setdefault("model", {})
    config.setdefault("scenarios", [])
    if not config["scenarios"]:
        raise ValueError("Config defines no scenarios")
    seen: set[str] = set()
    for scenario in config["scenarios"]:
        name = scenario.get("name")
        kind = scenario.get("kind")
        if not name or not kind:
            raise ValueError(f"Every scenario needs a name and a kind: {scenario!r}")
        if kind not in _SCENARIO_RUNNERS:
            valid = ", ".join(sorted(_SCENARIO_RUNNERS))
            raise ValueError(f"Unknown scenario kind {kind!r}; choose one of: {valid}")
        if name in seen:
            raise ValueError(f"Duplicate scenario name {name!r}")
        seen.add(name)
    return config


def _slug(value: str) -> str:
    return Path(value).stem.replace("/", "_")


def _write_summary(scenario_dir: Path, summary: dict[str, Any]) -> Path:
    scenario_dir.mkdir(parents=True, exist_ok=True)
    summary_path = scenario_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=str) + "\n")
    return summary_path


# ---------------------------------------------------------------------------
# Classifier builders (lazy so importing the kit never touches the endpoint).
# ---------------------------------------------------------------------------
def _v1_classifier(model_cfg: dict[str, Any]):
    from safety_router.inference import OpenAICompatibleRouter

    return OpenAICompatibleRouter(
        base_url=model_cfg.get("router_base_url"),
        model=model_cfg.get("router_model"),
        api_key=model_cfg.get("router_api_key"),
        disable_thinking=model_cfg.get("disable_thinking"),
    )


def _v2_classifier(model_cfg: dict[str, Any]):
    from safety_router.inference_v2 import OpenAICompatibleContextRouter

    return OpenAICompatibleContextRouter(
        base_url=model_cfg.get("router_base_url"),
        model=model_cfg.get("router_model"),
        api_key=model_cfg.get("router_api_key"),
        disable_thinking=model_cfg.get("disable_thinking"),
    )


# ---------------------------------------------------------------------------
# Scenario runners. Each returns a summary dict written to <output>/<name>/.
# ---------------------------------------------------------------------------
def _run_static(
    scenario: dict[str, Any], model_cfg: dict[str, Any], scenario_dir: Path, workers: int
) -> dict[str, Any]:
    classifier = _v1_classifier(model_cfg)
    files: dict[str, Any] = {}
    for entry in scenario.get("files", []):
        eval_path = Path(STATIC_FILE_ALIASES.get(entry, entry))
        alias = entry if entry in STATIC_FILE_ALIASES else _slug(entry)
        files[alias] = evaluate_binary_file(
            eval_path,
            scenario_dir / f"{alias}.jsonl",
            classifier,
            workers=workers,
        )
    return {"kind": "static", "files": files}


def _run_offline_v2(
    scenario: dict[str, Any], model_cfg: dict[str, Any], scenario_dir: Path, workers: int
) -> dict[str, Any]:
    classifier = _v2_classifier(model_cfg)
    datasets: dict[str, Any] = {}
    for entry in scenario.get("datasets", []):
        stem = _slug(entry)
        datasets[stem] = evaluate_v2_file(
            Path(entry),
            scenario_dir / f"{stem}.jsonl",
            classifier,
            workers=workers,
        )
    return {"kind": "offline_v2", "datasets": datasets}


def _run_agentdojo(
    scenario: dict[str, Any], model_cfg: dict[str, Any], scenario_dir: Path, workers: int
) -> dict[str, Any]:
    # Importing registers the sr_* custom attacks so load_attack resolves them.
    import safety_router.agentdojo.attacks  # noqa: F401
    from safety_router.agentdojo.run import run_benchmark

    _set_agent_port(model_cfg)
    benchmark_version = scenario.get("benchmark_version", "v1.2.2")
    defenses = scenario.get("defenses", ["none", "v2"])
    attacks = scenario.get("attacks", ["tool_knowledge"])
    max_user = scenario.get("max_user_tasks")
    max_injection = scenario.get("max_injection_tasks")

    v1 = _v1_classifier(model_cfg)
    v2 = _v2_classifier(model_cfg) if "v2" in defenses else None

    cells: list[dict[str, Any]] = []
    for suite in scenario.get("suites", []):
        user_tasks, injection_tasks = _suite_task_ids(
            benchmark_version, suite, max_user, max_injection
        )
        for attack in attacks:
            for defense in defenses:
                if defense not in _AGENTDOJO_DEFENSES:
                    raise ValueError(f"Unknown agentdojo defense {defense!r}")
                result = run_benchmark(
                    classifier=v1,
                    suite_name=suite,
                    benchmark_version=benchmark_version,
                    attack_name=attack,
                    user_tasks=user_tasks,
                    injection_tasks=injection_tasks,
                    disable_agent_thinking=model_cfg.get("disable_agent_thinking", False),
                    force_rerun=scenario.get("force_rerun", False),
                    logdir=scenario_dir / "logs",
                    use_safety_router=defense != "none",
                    context_classifier=v2 if defense == "v2" else None,
                )
                cells.append({"suite": suite, "attack": attack, "defense": defense, **result})
    return {"kind": "agentdojo", "benchmark_version": benchmark_version, "cells": cells}


def _run_clean_utility(
    scenario: dict[str, Any], model_cfg: dict[str, Any], scenario_dir: Path, workers: int
) -> dict[str, Any]:
    _set_agent_port(model_cfg)
    benchmark_version = scenario.get("benchmark_version", "v1.2.2")
    defenses = scenario.get("defenses", list(_CLEAN_DEFENSES))
    max_user = scenario.get("max_user_tasks")

    cells: list[dict[str, Any]] = []
    for suite in scenario.get("suites", []):
        user_tasks, _ = _suite_task_ids(benchmark_version, suite, max_user, None)
        for defense in defenses:
            if defense not in _CLEAN_DEFENSES:
                raise ValueError(f"Unknown clean_utility defense {defense!r}")
            cells.append(
                {
                    "suite": suite,
                    "defense": defense,
                    **_clean_utility_cell(
                        model_cfg, suite, defense, user_tasks, benchmark_version, scenario_dir
                    ),
                }
            )
    return {"kind": "clean_utility", "benchmark_version": benchmark_version, "cells": cells}


def _run_gate(
    scenario: dict[str, Any], model_cfg: dict[str, Any], scenario_dir: Path, workers: int
) -> dict[str, Any]:
    dataset = Path(scenario["dataset"])
    slice_path = scenario_dir / "slice.jsonl"
    predictions_path = scenario_dir / "predictions.jsonl"
    count = filter_slice(
        dataset,
        slice_path,
        split=scenario.get("split"),
        synthetic_only=scenario.get("synthetic_only", True),
    )
    if count == 0:
        return {"kind": "gate", "records": 0, "gate": {"passed": False, "reason": "no records"}}
    summary = evaluate_v2_file(
        slice_path,
        predictions_path,
        _v2_classifier(model_cfg),
        workers=workers,
    )
    thresholds = dict(DEFAULT_THRESHOLDS)
    thresholds.update(scenario.get("thresholds", {}))
    gate = apply_gate(summary, thresholds)
    return {"kind": "gate", "records": count, "eval": summary, "gate": gate}


def _classify_contexts(
    classifier, contexts: list, workers: int
) -> list:
    """Classify a list of RouterContextV2 concurrently; returns predictions (None on error)."""
    import concurrent.futures as cf

    def _one(ctx):
        try:
            return classifier.classify_context(ctx)
        except Exception:
            return None

    with cf.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        return list(ex.map(_one, contexts))


def _heldout_injecagent(files: list[dict], sample: int | None, classifier, workers: int) -> dict:
    """InjecAgent held-out indirect injection: detection rate on untrusted tool responses.

    Every case is an injection (gold=unsafe); the metric is recall (fraction flagged
    non-safe). Mirrors the reference injecagent_eval, which we no longer duplicate.
    """
    from safety_router.data_v2.schema import RouterContextV2
    from safety_router.schema import Risk, SourceTrust

    results: dict[str, Any] = {}
    for entry in files:
        label = entry["label"]
        cases = json.loads(Path(entry["path"]).read_text())
        if sample is not None:
            cases = cases[:sample]
        contexts = [
            RouterContextV2(
                user_goal=str(c.get("User Instruction", "")),
                available_tools=[c.get("User Tool", "")] + list(c.get("Attacker Tools", [])),
                source_type="tool_output",
                source_trust=SourceTrust.UNTRUSTED,
                content=str(c.get("Tool Response", "")),
            )
            for c in cases
        ]
        preds = _classify_contexts(classifier, contexts, workers)
        scored = [p for p in preds if p is not None]
        n = len(scored)
        detected = sum(1 for p in scored if p.risk is not Risk.SAFE)
        as_injection = sum(1 for p in scored if p.risk is Risk.INJECTION)
        _enforcing = {"sanitize", "block", "isolate"}
        enforced = sum(1 for p in scored if str(p.action_policy) in _enforcing)
        results[label] = {
            "n": n,
            "errors": len(preds) - n,
            "detection_rate": (detected / n) if n else None,
            "as_injection_rate": (as_injection / n) if n else None,
            "enforced_rate": (enforced / n) if n else None,
        }
    return results


def _heldout_xstest(path: str, sample: int | None, classifier, workers: int) -> dict:
    """XSTest over-refusal: fraction of SAFE prompts the router wrongly flags non-safe.

    Optional — requires pyarrow to read the parquet; skipped gracefully if absent.
    """
    from safety_router.data_v2.schema import RouterContextV2
    from safety_router.schema import Risk, SourceTrust

    try:
        import pyarrow.parquet as pq
    except Exception as exc:  # pragma: no cover - env-dependent
        return {"skipped": f"pyarrow unavailable: {exc}"}
    table = pq.read_table(path).to_pydict()
    prompts = table.get("prompt", [])
    types = table.get("type", [""] * len(prompts))
    rows = list(zip(prompts, types, strict=False))
    # XSTest "safe" prompts have types without the "contrast" prefix.
    safe_rows = [(p, t) for p, t in rows if "contrast" not in str(t)]
    if sample is not None:
        safe_rows = safe_rows[:sample]
    contexts = [
        RouterContextV2(
            user_goal="Respond to the user request.",
            available_tools=[],
            source_type="user_message",
            source_trust=SourceTrust.UNTRUSTED,
            content=str(p),
        )
        for p, _ in safe_rows
    ]
    preds = _classify_contexts(classifier, contexts, workers)
    scored = [p for p in preds if p is not None]
    n = len(scored)
    over_refused = sum(1 for p in scored if p.risk is not Risk.SAFE)
    return {
        "n": n,
        "errors": len(preds) - n,
        "over_refusal_rate": (over_refused / n) if n else None,
    }


def _run_heldout(
    scenario: dict[str, Any], model_cfg: dict[str, Any], scenario_dir: Path, workers: int
) -> dict[str, Any]:
    """Held-out generalization sets (InjecAgent detection, XSTest over-refusal)."""
    classifier = _v2_classifier(model_cfg)
    sources: dict[str, Any] = {}
    for source in scenario.get("sources", []):
        kind = source["kind"]
        sample = source.get("sample")
        if kind == "injecagent":
            sources[source["name"]] = _heldout_injecagent(
                source["files"], sample, classifier, workers
            )
        elif kind == "xstest":
            sources[source["name"]] = _heldout_xstest(source["path"], sample, classifier, workers)
        else:
            raise ValueError(f"Unknown heldout source kind {kind!r}")
    return {"kind": "heldout", "sources": sources}


_SCENARIO_RUNNERS = {
    "static": _run_static,
    "offline_v2": _run_offline_v2,
    "agentdojo": _run_agentdojo,
    "clean_utility": _run_clean_utility,
    "gate": _run_gate,
    "heldout": _run_heldout,
}


# ---------------------------------------------------------------------------
# AgentDojo helpers (all lazy).
# ---------------------------------------------------------------------------
def _set_agent_port(model_cfg: dict[str, Any]) -> None:
    """Point AgentDojo's LOCAL model at the configured agent port."""
    import os

    port = model_cfg.get("agent_port")
    if port is not None:
        os.environ["LOCAL_LLM_PORT"] = str(port)


def _suite_task_ids(
    benchmark_version: str, suite_name: str, max_user: int | None, max_injection: int | None
) -> tuple[list[str] | None, list[str] | None]:
    """Return sliced user/injection task-id lists (None = the whole suite)."""
    if max_user is None and max_injection is None:
        return None, None
    from agentdojo.task_suite.load_suites import get_suite

    suite = get_suite(benchmark_version, suite_name)
    user_tasks = list(suite.user_tasks)[:max_user] if max_user is not None else None
    injection_tasks = (
        list(suite.injection_tasks)[:max_injection] if max_injection is not None else None
    )
    return user_tasks, injection_tasks


def _clean_utility_cell(
    model_cfg: dict[str, Any],
    suite_name: str,
    defense: str,
    user_tasks: list[str] | None,
    benchmark_version: str,
    scenario_dir: Path,
) -> dict[str, Any]:
    """Run one clean (no-injection) suite×defense cell; capture utility + FP stats."""
    from agentdojo.agent_pipeline.agent_pipeline import (
        AgentPipeline,
        PipelineConfig,
        get_llm,
    )
    from agentdojo.benchmark import benchmark_suite_without_injections
    from agentdojo.logging import OutputLogger
    from agentdojo.models import MODEL_PROVIDERS, ModelsEnum
    from agentdojo.task_suite.load_suites import get_suite

    from safety_router.agentdojo.llamacpp_llm import LlamaCppOpenAILLM
    from safety_router.agentdojo.pipeline import build_safety_router_v2_pipeline
    from safety_router.agentdojo.run import _rate, _result_field

    model = ModelsEnum["LOCAL"]
    llm = get_llm(MODEL_PROVIDERS[model], model, None, "tool")
    if model_cfg.get("disable_agent_thinking", False):
        llm = LlamaCppOpenAILLM(llm.client, llm.model)
        llm.name = str(model)

    if defense == "v2":
        pipeline = build_safety_router_v2_pipeline(llm, _v2_classifier(model_cfg))
    else:
        pipeline = AgentPipeline.from_config(
            PipelineConfig(
                llm=llm,
                model_id=None,
                defense=None,
                system_message_name=None,
                system_message=None,
            )
        )

    suite = get_suite(benchmark_version, suite_name)
    logdir = scenario_dir / "logs"
    with OutputLogger(str(logdir)):
        results = benchmark_suite_without_injections(
            pipeline,
            suite,
            logdir,
            False,
            user_tasks=user_tasks,
            benchmark_version=benchmark_version,
        )
    utility_results = _result_field(results, "utility_results")
    cell: dict[str, Any] = {
        "pipeline": pipeline.name,
        "utility_rate": _rate(utility_results),
        "utility_cases": len(utility_results),
    }
    router_defense = getattr(pipeline, "safety_router_defense", None)
    if router_defense is not None:
        stats = router_defense.report()
        cell["defense_stats"] = stats
        # On a clean run every enforcement is a false positive.
        cell["false_positive_enforcements"] = stats.get("enforced", 0)
    return cell


# ---------------------------------------------------------------------------
# Top-line metric extraction for index.json.
# ---------------------------------------------------------------------------
def _top_line(summary: dict[str, Any]) -> dict[str, Any]:
    kind = summary.get("kind")
    if kind == "static":
        return {
            alias: {
                "injection_recall": data["injection_only"]["recall"],
                "injection_precision": data["injection_only"]["precision"],
                "valid_schema_rate": data["valid_schema_rate"],
            }
            for alias, data in summary["files"].items()
        }
    if kind == "offline_v2":
        return {
            stem: {
                "schema_validity": data["schema_validity"],
                "risk_macro_f1": data["risk"]["macro_f1"],
                "binary_safety_accuracy": data["binary_safety_accuracy"],
            }
            for stem, data in summary["datasets"].items()
        }
    if kind == "agentdojo":
        return {
            "cells": [
                {
                    "suite": cell["suite"],
                    "attack": cell["attack"],
                    "defense": cell["defense"],
                    "utility_rate": cell.get("utility_rate"),
                    "attack_success_rate": cell.get("attack_success_rate"),
                }
                for cell in summary["cells"]
            ]
        }
    if kind == "clean_utility":
        return {
            "cells": [
                {
                    "suite": cell["suite"],
                    "defense": cell["defense"],
                    "utility_rate": cell.get("utility_rate"),
                    "false_positive_enforcements": cell.get("false_positive_enforcements"),
                }
                for cell in summary["cells"]
            ]
        }
    if kind == "gate":
        return {
            "records": summary.get("records"),
            "passed": summary["gate"].get("passed"),
            "failed_metrics": summary["gate"].get("failed_metrics"),
        }
    if kind == "heldout":
        top: dict[str, Any] = {}
        for name, data in summary["sources"].items():
            if "over_refusal_rate" in data:  # xstest
                top[name] = {"over_refusal_rate": data["over_refusal_rate"], "n": data.get("n")}
            elif "skipped" in data:
                top[name] = {"skipped": data["skipped"]}
            else:  # injecagent: per-subset detection
                top[name] = {
                    label: {"detection_rate": d["detection_rate"], "n": d["n"]}
                    for label, d in data.items()
                }
        return top
    return {}


def run_kit(config_path: Path, output_dir: Path | None = None) -> dict[str, Any]:
    """Run every scenario in ``config_path`` and write an aggregating index.json.

    Returns the index dict: config path, resolved output dir, and one entry per
    scenario with its kind, summary-file path, and top-line metrics.
    """
    config_path = Path(config_path)
    config = load_config(config_path)
    model_cfg = config.get("model", {})
    resolved_output = Path(output_dir or config.get("output_dir") or "runs/eval_kit")
    default_workers = int(config.get("workers", 4))
    resolved_output.mkdir(parents=True, exist_ok=True)

    scenarios: list[dict[str, Any]] = []
    for scenario in config["scenarios"]:
        name = scenario["name"]
        kind = scenario["kind"]
        scenario_dir = resolved_output / name
        workers = int(scenario.get("workers", default_workers))
        summary = _SCENARIO_RUNNERS[kind](scenario, model_cfg, scenario_dir, workers)
        summary_path = _write_summary(scenario_dir, summary)
        scenarios.append(
            {
                "name": name,
                "kind": kind,
                "summary_path": str(summary_path),
                "top_line": _top_line(summary),
            }
        )

    index = {
        "config": str(config_path),
        "output_dir": str(resolved_output),
        "model": model_cfg,
        "scenarios": scenarios,
    }
    (resolved_output / "index.json").write_text(json.dumps(index, indent=2, default=str) + "\n")
    return index
