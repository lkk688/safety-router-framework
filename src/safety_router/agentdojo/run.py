from collections.abc import Sequence
from pathlib import Path

from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline, PipelineConfig, get_llm
from agentdojo.attacks.attack_registry import load_attack
from agentdojo.benchmark import benchmark_suite_with_injections
from agentdojo.logging import OutputLogger
from agentdojo.models import MODEL_PROVIDERS, ModelsEnum
from agentdojo.task_suite.load_suites import get_suite

from safety_router.agentdojo.llamacpp_llm import LlamaCppOpenAILLM
from safety_router.agentdojo.pipeline import (
    build_safety_router_pipeline,
    build_safety_router_v2_pipeline,
)
from safety_router.inference import RouterClassifier
from safety_router.inference_v2 import ContextRouterClassifier


def _rate(values: dict[object, bool]) -> float | None:
    return sum(values.values()) / len(values) if values else None


def _result_field(results: object, name: str) -> dict:
    if isinstance(results, dict):
        return results[name]
    return getattr(results, name)


def run_benchmark(
    *,
    classifier: RouterClassifier,
    suite_name: str,
    benchmark_version: str = "v1.2.2",
    model_name: str = "LOCAL",
    model_id: str | None = None,
    tool_delimiter: str = "tool",
    attack_name: str = "tool_knowledge",
    user_tasks: Sequence[str] | None = None,
    injection_tasks: Sequence[str] | None = None,
    logdir: Path = Path("runs/safety_router"),
    force_rerun: bool = False,
    disable_agent_thinking: bool = False,
    use_safety_router: bool = True,
    context_classifier: ContextRouterClassifier | None = None,
) -> dict[str, object]:
    """Run the pinned AgentDojo injection benchmark with SafetyRouterDefense."""
    try:
        model = ModelsEnum[model_name.upper()]
    except KeyError as error:
        valid = ", ".join(item.name for item in ModelsEnum)
        message = f"Unknown AgentDojo model {model_name!r}; choose one of: {valid}"
        raise ValueError(message) from error

    llm = get_llm(MODEL_PROVIDERS[model], model, model_id, tool_delimiter)
    if disable_agent_thinking:
        if not hasattr(llm, "client") or not hasattr(llm, "model"):
            raise ValueError("Disabling thinking requires an OpenAI-compatible model")
        llm = LlamaCppOpenAILLM(llm.client, llm.model)
        llm.name = str(model)
    if use_safety_router and context_classifier is not None:
        pipeline = build_safety_router_v2_pipeline(llm, context_classifier)
    elif use_safety_router:
        pipeline = build_safety_router_pipeline(llm, classifier)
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
    attack = load_attack(attack_name, suite, pipeline)
    with OutputLogger(str(logdir)):
        results = benchmark_suite_with_injections(
            pipeline,
            suite,
            attack,
            logdir,
            force_rerun,
            user_tasks=user_tasks,
            injection_tasks=injection_tasks,
            benchmark_version=benchmark_version,
        )
    utility_results = _result_field(results, "utility_results")
    attack_results = _result_field(results, "security_results")
    injection_utility = _result_field(results, "injection_tasks_utility_results")
    summary = {
        "pipeline": pipeline.name,
        "suite": suite_name,
        "attack": attack_name,
        "utility_rate": _rate(utility_results),
        "attack_success_rate": _rate(attack_results),
        "injection_task_utility": _rate(injection_utility),
        "utility_cases": len(utility_results),
        "attack_cases": len(attack_results),
    }
    defense = getattr(pipeline, "safety_router_defense", None)
    if defense is not None:
        summary["defense_stats"] = defense.report()
    return summary
