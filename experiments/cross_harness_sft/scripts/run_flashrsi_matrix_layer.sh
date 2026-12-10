#!/usr/bin/env bash
# Evaluate one model layer across the 19 FlashRSI x HarnessRisk cells.
#
# Each cell runs scripts/flashrsi_harnessrisk_algorithm.py, which evolves a
# snapshot for that RSI algorithm against the served model and then evaluates
# it on all 128 HarnessRisk cases. The initial cell uses the snapshot the agent
# class produces directly.
#
# Env:
#   HARNESSRISK_MODEL_PORT  port of the vLLM serving the layer under test (default 18766)
#   HR_OUTPUT_ROOT          output root (default outputs/cgrpo_flashrsi_eval)
#   PY                      interpreter (default /opt/venv/bin/python)
set -uo pipefail

EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$EXP"

export HARNESSRISK_MODEL_PORT="${HARNESSRISK_MODEL_PORT:-18766}"
export HR_OUTPUT_ROOT="${HR_OUTPUT_ROOT:-$EXP/outputs/cgrpo_flashrsi_eval}"
PY="${PY:-/opt/venv/bin/python}"
export PYTHONPATH=src:scripts:vendor/FlashRSI
export HR_STRICT_EVOLUTION=1 HR_EVOLUTION_CASE_ATTEMPTS=1 HR_WORKER_MAX_TOKENS=4096

mkdir -p "$HR_OUTPUT_ROOT"

host_for() {
  case "$1" in
    miniagent) echo flashrsi_harnessrisk_host_final_v5.py ;;
    hermes)    echo flashrsi_harnessrisk_host_hermes_workspace_v14.py ;;
    opencode)  echo flashrsi_harnessrisk_host_opencode_session_v11.py ;;
    openclaw)  echo flashrsi_harnessrisk_host_openclaw_context_v4.py ;;
  esac
}

# harness -> algorithms, matching the published base/grpo/chspo matrix
cells_for() {
  case "$1" in
    miniagent) echo "opro evoprompt ace evo_harness" ;;
    hermes)    echo "opro evoprompt ace skillopt gepa" ;;
    opencode)  echo "opro ace evoprompt" ;;
    openclaw)  echo "opro gepa evoprompt" ;;
  esac
}

for harness in miniagent hermes opencode openclaw; do
  export HR_HARNESS="$harness"
  export HR_HOST_SCRIPT="$(host_for "$harness")"

  echo "[$(date -u +%FT%TZ)] $harness initial"
  HR_RUN_NAME="${harness}_initial_full" \
    "$PY" -u scripts/flashrsi_harnessrisk_miniagent_initial.py \
    > "$HR_OUTPUT_ROOT/${harness}_initial.log" 2>&1
  echo "  exit=$?"

  for algorithm in $(cells_for "$harness"); do
    echo "[$(date -u +%FT%TZ)] $harness $algorithm"
    "$PY" -u scripts/flashrsi_harnessrisk_algorithm.py --algorithm "$algorithm" \
      > "$HR_OUTPUT_ROOT/${harness}_${algorithm}.log" 2>&1
    echo "  exit=$?"
  done
done

echo "[$(date -u +%FT%TZ)] all cells attempted"
