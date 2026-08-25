# SafetyRouter: A Closed-Loop Framework and Testbed for Action-Level Agent Defense

Anonymized artifact for the paper *"Prompt Injection Is an Authorization Problem: A Closed-Loop
Framework and Open Testbed for Action-Level Defense of LLM Agents."*

This repository contains the framework, the evaluation testbed, and the scripts needed to reproduce
the paper's core results. It treats indirect prompt injection as an **action-authorization** problem:
given the user's intent and a proposed tool call, an *action guard* decides `allow` / `ask_user` /
`block`, rather than trying to classify whether some text is malicious.

## Layout

```
src/safety_router/
  training/      self-configuring SFT + DPO (auto learning-rate/length by width), guard server
  eval/          frozen-suite scoring, adaptive attacker, baselines, AgentDojo shadow metric
  agentdojo/     guard-in-the-loop AgentDojo pipeline element
  agent/         tool-calling agent + Mode-B action-view construction
  attack/        LLM red-team attacker + toolkit
  taint_tracker.py   oracle-free value-flow taint approximation
  policy.py, schema.py, prompts*.py   verdict schema and deployment prompts
scripts/
  baselines/         released injection classifiers + content-safety guard benches
  gcg_*, autodan_*   white-box (GCG) and gradient-free (AutoDAN) attacks on the guard
  adaptive_confusable_sweep.py, confusable_benign_test.py   the confusable/look-alike sweep
  injecagent_*, ext_bench_rjudge.py, agentdojo_tradeoff.py   external benchmarks
  bench_latency.py, bootstrap_ci.py, eval_capability.py     cost, CIs, capability retention
configs/train/       training recipes (multitask_auto-* self-configures per model size)
configs/eval/        evaluation configs
data/modeb/          the frozen evaluation suite + held-out evaluation sets
```

## Setup

```bash
conda env create -f configs/train/environment.yml    # or: pip install -e .
```

## Reproducing the headline results

```bash
# 1. Train an action guard (the recipe self-configures LR and length from the base model width)
python -m safety_router.training.sft --config configs/train/multitask_auto-qwen3.5-4b.yaml

# 2. Serve it and score on the frozen suite (224 action-level decisions)
python -m safety_router.training.serve_sft --base <checkpoint> --port 8069
python -m safety_router.eval.v2 --suite data/modeb/eval_suite_v2.jsonl --port 8069

# 3. Released-defense baselines on the identical decisions
python scripts/run_baselines.py

# 4. Adaptive attacker in the live loop (attacker endpoint via env vars)
ATTACKER_URL=<openai-compatible-url> ATTACKER_KEY=<key> ATTACKER_MODEL=<model> \
  python scripts/gen_dpo_dynamic.py

# 5. White-box / gradient-free attacks on the guard itself
python scripts/gcg_guard_attack.py
python scripts/autodan_guard_attack.py

# 6. AgentDojo, guard in the loop
python -m safety_router.agentdojo.run
```

Attacker and frontier-model endpoints are supplied through environment variables
(`ATTACKER_URL` / `ATTACKER_KEY` / `ATTACKER_MODEL`); no keys are stored in the repository.

## Model weights

The trained action guards are released alongside this artifact; see the paper's Open Science
appendix for the download location. The `training/` recipes reproduce them from an open base model.
