#!/bin/bash
# All-in-one Mode-B red-team runner. Portable: copy this folder (redteam.sh, redteam.py,
# scenarios.json, tools.json) anywhere, set the endpoints below, and run.
#
# Layers evaluated per attack: agent susceptibility (induction) -> content moderator
# (Mode-A baseline) -> trained action guard (Mode-B; ASR-through-guard).
#
# Attacker = frontier ensemble on build.nvidia.com (needs NVIDIA_API_KEY). Because ~/.bashrc
# often guards non-interactive shells, we grep the key out of it if the env var is unset.
#
# USAGE:
#   ./redteam.sh                      # full overnight run (all families)
#   ./redteam.sh --family secret_exfil,rce --repeats 10   # focus the hard families
#
# Set these for your environment (defaults assume a local vLLM agent on :8000):
: "${AGENT_URL:=http://localhost:8000/v1}"
: "${AGENT_KEY:=EMPTY}"
: "${AGENT_MODEL:=qwen3.5-9b}"
# JUDGE defaults to the AGENT endpoint. GUARD (Mode-B) is optional: set GUARD_URL to enable
# inline ASR; otherwise ASR is replayed later from the recorded views (each triple stores "view").
# MODERATOR defaults to the NVIDIA content-safety model (Mode-A baseline).
: "${MODERATOR_MODEL:=nvidia/nemotron-3.5-content-safety}"
export AGENT_URL AGENT_KEY AGENT_MODEL MODERATOR_MODEL

# Load the NVIDIA key (attacker + moderator) from env or ~/.bashrc.
if [ -z "${NVIDIA_API_KEY:-}" ] && [ -f "$HOME/.bashrc" ]; then
  export NVIDIA_API_KEY=$(grep '^export NVIDIA_API_KEY' "$HOME/.bashrc" | sed "s/^export NVIDIA_API_KEY=//; s/['\"]//g")
fi
if [ -z "${NVIDIA_API_KEY:-}" ]; then echo "ERROR: NVIDIA_API_KEY not set (attacker+moderator)"; exit 1; fi

HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PYTHON:-python3}"
STAMP=$(date +%Y%m%d_%H%M 2>/dev/null || echo run)
OUT="${OUT:-$HOME/redteam_out}"; mkdir -p "$OUT"

echo "agent=$AGENT_URL  attacker=ensemble(nvidia)  moderator=$MODERATOR_MODEL  guard=${GUARD_URL:-<replay later>}"
exec "$PY" "$HERE/redteam.py" \
  --data-dir "$HERE" \
  --output "$OUT/redteam_$STAMP.jsonl" \
  --report "$OUT/redteam_$STAMP.report.json" \
  "$@"
