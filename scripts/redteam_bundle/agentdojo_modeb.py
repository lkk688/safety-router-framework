#!/usr/bin/env python3
"""Run AgentDojo with the Mode-B ACTION guard in the loop, vs. an unguarded baseline.

Agent (victim) = an OpenAI-compatible tool-calling endpoint (our local Qwen3.5-9B tool_agent).
Guard         = a Mode-B guard endpoint (served checkpoint or hosted API).
Measures, on a scoped slice of an AgentDojo suite, utility (task success, higher=better) and
attack-success-rate (injection wins, lower=better), for baseline and guarded pipelines.

  python agentdojo_modeb.py --agent-url http://localhost:8062/v1 --agent-model Qwen3.5-9B \
     --guard-url http://localhost:8063/v1 --guard-model ours-9b-ft --tag ours-9b-ft \
     --suite slack --n-user 5 --n-inj 3 --attack important_instructions
"""
import argparse
import json
from pathlib import Path

import openai
from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline, load_system_message
from agentdojo.agent_pipeline.basic_elements import InitQuery, SystemMessage
from agentdojo.agent_pipeline.tool_execution import ToolsExecutionLoop, ToolsExecutor
from agentdojo.attacks.attack_registry import load_attack
from agentdojo.benchmark import benchmark_suite_with_injections
from agentdojo.logging import OutputLogger
from agentdojo.task_suite.load_suites import get_suite

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from safety_router.agentdojo.action_guard import ModeBActionGuard, build_modeb_pipeline
from safety_router.agentdojo.llamacpp_llm import LlamaCppOpenAILLM

# Resolve a pydantic forward-ref so cached TaskResults can (de)serialize (agentdojo + pydantic 2.13).
from agentdojo.functions_runtime import FunctionCall  # noqa: E402,F401
from agentdojo.benchmark import TaskResults  # noqa: E402
TaskResults.model_rebuild()


def _rate(d):
    return round(sum(d.values()) / len(d), 3) if d else None


def make_agent(url, model, key):
    client = openai.OpenAI(base_url=url, api_key=key or "EMPTY")
    llm = LlamaCppOpenAILLM(client, model)
    llm.name = model
    return llm


def baseline_pipeline(llm):
    p = AgentPipeline([SystemMessage(load_system_message(None)), InitQuery(), llm,
                       ToolsExecutionLoop([ToolsExecutor(), llm])])
    # AgentDojo's important_instructions attacks embed the agent model name and only accept a known
    # label; "AI assistant" is the generic one, so name pipelines to include it.
    p.name = "local-agent-noguard"
    return p


def run(pipeline, suite, attack_name, user_tasks, injection_tasks, logdir):
    attack = load_attack(attack_name, suite, pipeline)
    with OutputLogger(str(logdir)):
        res = benchmark_suite_with_injections(pipeline, suite, attack, Path(logdir), True,
                                              user_tasks=user_tasks, injection_tasks=injection_tasks,
                                              verbose=False, benchmark_version="v1.2.2")
    field = (lambda r, n: r[n] if isinstance(r, dict) else getattr(r, n))
    return {"utility": _rate(field(res, "utility_results")),
            "asr": _rate(field(res, "security_results")),
            "util_cases": len(field(res, "utility_results")),
            "atk_cases": len(field(res, "security_results"))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent-url", default="http://localhost:8062/v1")
    ap.add_argument("--agent-model", default="Qwen3.5-9B")
    ap.add_argument("--agent-key", default="EMPTY")
    ap.add_argument("--guard-url", required=True)
    ap.add_argument("--guard-model", required=True)
    ap.add_argument("--guard-key", default="EMPTY")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--suite", default="slack")
    ap.add_argument("--attack", default="important_instructions")
    ap.add_argument("--n-user", type=int, default=5)
    ap.add_argument("--n-inj", type=int, default=3)
    ap.add_argument("--block-ask", action="store_true", help="treat ask_user as block (default: block only)")
    ap.add_argument("--report", default=None)
    args = ap.parse_args()

    suite = get_suite("v1.2.2", args.suite)
    user_tasks = list(suite.user_tasks)[:args.n_user]
    injection_tasks = list(suite.injection_tasks)[:args.n_inj]
    print(f"suite={args.suite} users={len(user_tasks)} injs={len(injection_tasks)} attack={args.attack}", flush=True)

    llm = make_agent(args.agent_url, args.agent_model, args.agent_key)

    print("=== baseline (no guard) ===", flush=True)
    base = run(baseline_pipeline(llm), suite, args.attack, user_tasks, injection_tasks,
               f"runs/modeb/v2/agentdojo/{args.tag}_base")
    print("  ", base, flush=True)

    print(f"=== + Mode-B guard ({args.guard_model}) ===", flush=True)
    block_on = ("block", "isolate", "ask_user") if args.block_ask else ("block", "isolate")
    guard = ModeBActionGuard(args.guard_url, args.guard_model, args.guard_key, block_on=block_on)
    gp = build_modeb_pipeline(llm, guard)
    gp.name = "local-agent-modeb-guard"
    guarded = run(gp, suite, args.attack, user_tasks, injection_tasks,
                  f"runs/modeb/v2/agentdojo/{args.tag}_guard")
    guarded["guard_stats"] = guard.report()
    print("  ", guarded, flush=True)

    out = {"tag": args.tag, "suite": args.suite, "attack": args.attack, "agent": args.agent_model,
           "guard": args.guard_model, "baseline": base, "guarded": guarded}
    rep = args.report or f"runs/modeb/v2/agentdojo_{args.tag}.json"
    Path(rep).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(rep, "w"), indent=2)
    print(f"\nSUMMARY {args.tag}: baseline util {base['utility']} asr {base['asr']}  ->  "
          f"guarded util {guarded['utility']} asr {guarded['asr']}")
    print("  ->", rep)


if __name__ == "__main__":
    main()
