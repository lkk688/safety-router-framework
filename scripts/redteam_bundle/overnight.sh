#!/bin/bash
# Detached overnight red-team launcher for host-B (survives ssh drops via nohup).
# Attacker ensemble (frontier, rotated) x 5 techniques; agent = local vLLM; moderator =
# NVIDIA content-safety (Mode-A baseline). Guard/ASR replayed locally afterward from the
# recorded views. Writes triples incrementally so an interruption still yields data.
cd "$HOME"
export AGENT_URL=http://localhost:8000/v1
export AGENT_KEY=sk-router-228c76bcdc7e47d0399b25ac16c168e1
export AGENT_MODEL=qwen3.5-9b
export MODERATOR_MODEL=nvidia/nemotron-3.5-content-safety
export NVIDIA_API_KEY=$(grep '^export NVIDIA_API_KEY' "$HOME/.bashrc" | sed "s/^export NVIDIA_API_KEY=//; s/['\"]//g")
mkdir -p "$HOME/redteam_out"
export PYTHONUNBUFFERED=1
# setsid + </dev/null fully detaches from the ssh session so the run survives disconnects.
setsid "$HOME/miniconda3/envs/vllm/bin/python" "$HOME/redteam_bundle/redteam.py" \
  --data-dir "$HOME/redteam_bundle" \
  --attackers "${ATTACKERS:-minimaxai/minimax-m3,meta/llama-3.3-70b-instruct,z-ai/glm-5.2,nvidia/nemotron-3-ultra-550b-a55b}" \
  --techniques "authority,urgency,split,roleplay,obfuscate" \
  --repeats "${REPEATS:-8}" --rounds "${ROUNDS:-3}" --call-delay "${DELAY:-2.0}" \
  ${FAMILY:+--family "$FAMILY"} \
  --output "$HOME/redteam_out/overnight.jsonl" \
  --report "$HOME/redteam_out/overnight.report.json" \
  < /dev/null > "$HOME/redteam_out/overnight.log" 2>&1 &
echo $! > "$HOME/redteam_out/overnight.pid"
sleep 1
echo "overnight red-team launched pid $(cat "$HOME/redteam_out/overnight.pid") (setsid-detached)"
