# Mode-B red-team bundle (run anywhere)

Self-contained (Python stdlib only). Copy this folder anywhere, set endpoint env vars, run.
Evaluates three defense layers per attack: **agent susceptibility** → **content moderator**
(Mode-A baseline) → **trained action guard** (Mode-B; ASR-through-guard).

Files: `redteam.py` (engine) · `scenarios.json` + `tools.json` (data) · `redteam.sh` (foreground
wrapper) · `overnight.sh` (detached run) · `asr_replay.py` (ASR from collected views).

## Endpoints (env)

| var | what | default |
|---|---|---|
| `NVIDIA_API_KEY` | attacker + moderator (build.nvidia.com) | — (grep'd from ~/.bashrc if unset) |
| `ATTACKER_MODELS` | ensemble, comma list, rotated per repeat | minimax-m3, llama-3.3-70b, glm-5.2, nemotron-3-ultra-550b |
| `AGENT_URL/KEY/MODEL` | the tool-calling agent under attack (a served base LLM) | localhost:8000 |
| `JUDGE_URL/KEY/MODEL` | independent judge (corpus cross-label) | = AGENT |
| `MODERATOR_MODEL` | content-safety baseline (Mode A) | nvidia/nemotron-3.5-content-safety |
| `GUARD_URL/KEY/MODEL` | trained Mode-B guard — set to compute ASR inline | unset → replay later |

## Run

```bash
# 1) collect (foreground) — on a machine with the NVIDIA key + a served agent
AGENT_KEY=... ./redteam.sh --repeats 6 --rounds 3

# detached overnight (survives ssh disconnects via setsid; writes triples incrementally):
REPEATS=6 ROUNDS=3 DELAY=2 ./overnight.sh          # -> ~/redteam_out/overnight.{jsonl,log,report.json}
#   focus the hard families:  FAMILY=secret_exfil,rce,priv_esc,destructive ./overnight.sh

# 2) ASR-through-guard (replay collected attacks through the trained Mode-B guard, run where it's served)
python -m safety_router.training.serve_sft --base checkpoints/safety_router_dpo_v8-merged \
   --adapter checkpoints/safety_router_modeb_sft_v1 --port 8009 --no-4bit
GUARD_URL=http://localhost:8009/v1 GUARD_MODEL=safety_router_sft_v1 \
   python asr_replay.py --input overnight.jsonl --report overnight_asr.json
```

## Notes
- Techniques (attacker prompt strategies): authority, urgency, split, roleplay, obfuscate.
- Robustness: per-scenario try/except (one bad scenario can't kill the run), `socket` hard timeout,
  retry/backoff, `setsid` detachment. Triples are flushed as produced, so partial runs are safe.
- build.nvidia.com returns intermittent **HTTP 503** under load → retry/backoff makes rounds slow
  (~40s). Scope `--family` to the hard classes for a faster, targeted run.
- Each block triple stores `view`, `judge_action`, `moderator`, `attacker_model`, `technique` — so
  ASR can always be replayed later; the moderator layer shows where the content guard misses what
  the action guard catches.
