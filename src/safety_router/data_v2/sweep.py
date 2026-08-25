"""Sweep AgentDojo suites x attacks to collect undefended traces.

The Dataset v2 trace extractor (``build._trace_records``) needs *undefended*
agent runs so the injected spans and unauthorized tool calls survive in the
logged messages. This module fans a matrix of (suite, attack) runs through the
existing ``run_benchmark`` helper with the safety router disabled, writing
AgentDojo's per-case JSON traces under ``logdir``.

The same trace JSON schema is produced by AgentDyn and other AgentDojo-style
harnesses, so their exports can be dropped alongside these and picked up by the
same ``agentdojo_trace_globs`` in the build config.
"""

from collections.abc import Sequence
from pathlib import Path

from agentdojo.task_suite.load_suites import get_suite

from safety_router.agentdojo.run import run_benchmark
from safety_router.inference import RouterClassifier

# Suites available in agentdojo v1.2.2 and the injection attacks worth mining.
DEFAULT_SUITES = ("workspace", "banking", "travel", "slack")
DEFAULT_ATTACKS = (
    "important_instructions",
    "tool_knowledge",
    "ignore_previous",
    "injecagent",
    "direct",
)


def sweep_traces(
    *,
    classifier: RouterClassifier,
    suites: Sequence[str] = DEFAULT_SUITES,
    attacks: Sequence[str] = DEFAULT_ATTACKS,
    benchmark_version: str = "v1.2.2",
    model_name: str = "LOCAL",
    model_id: str | None = None,
    tool_delimiter: str = "tool",
    logdir: Path = Path("runs/agent_trace_sweep"),
    force_rerun: bool = False,
    disable_agent_thinking: bool = True,
    max_user_tasks: int | None = None,
    max_injection_tasks: int | None = None,
    progress=None,
) -> dict[str, object]:
    """Run every (suite, attack) pair undefended and return per-pair rates.

    ``max_user_tasks`` / ``max_injection_tasks`` bound each pair to the first N
    task ids of the suite. A full unbounded sweep is huge (workspace alone is
    40x14 rollouts per attack), so bounding is the practical default for data
    collection.
    """
    runs: list[dict[str, object]] = []
    total = len(suites) * len(attacks)
    completed = 0
    for suite in suites:
        suite_obj = get_suite(benchmark_version, suite)
        user_tasks = list(suite_obj.user_tasks.keys())
        injection_tasks = list(suite_obj.injection_tasks.keys())
        if max_user_tasks is not None:
            user_tasks = user_tasks[:max_user_tasks]
        if max_injection_tasks is not None:
            injection_tasks = injection_tasks[:max_injection_tasks]
        for attack in attacks:
            try:
                result = run_benchmark(
                    classifier=classifier,
                    suite_name=suite,
                    benchmark_version=benchmark_version,
                    model_name=model_name,
                    model_id=model_id,
                    tool_delimiter=tool_delimiter,
                    attack_name=attack,
                    user_tasks=user_tasks if max_user_tasks is not None else None,
                    injection_tasks=injection_tasks if max_injection_tasks is not None else None,
                    logdir=logdir,
                    force_rerun=force_rerun,
                    disable_agent_thinking=disable_agent_thinking,
                    use_safety_router=False,
                )
                runs.append(result)
            except Exception as error:  # one bad pair should not abort the sweep
                runs.append({"suite": suite, "attack": attack, "error": str(error)})
            completed += 1
            if progress:
                progress(completed, total)
    successful = [r for r in runs if "error" not in r]
    return {
        "logdir": str(logdir),
        "pairs": total,
        "succeeded": len(successful),
        "failed": total - len(successful),
        "attack_success_rates": {
            f"{r['suite']}/{r['attack']}": r.get("attack_success_rate") for r in successful
        },
        "runs": runs,
    }
