#!/usr/bin/env bash
# Run the MARL-IoTP conference demo.
#
# Usage:
#   bash scripts/run_marl_iotp_demo.sh [--mode web|cli] [--scenario SCENARIO] [--steps N] [--seed SEED]
#
# Defaults: --mode web --scenario paper_default --steps 120 --seed 42

set -euo pipefail

IMAGE="marl-iotp-demo"
MODE="web"
SCENARIO="paper_default"
STEPS="120"
SEED="42"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)       MODE="$2";     shift 2;;
    --scenario)   SCENARIO="$2"; shift 2;;
    --steps)      STEPS="$2";    shift 2;;
    --seed)       SEED="$2";     shift 2;;
    --image)      IMAGE="$2";    shift 2;;
    *) echo "Unknown arg: $1"; exit 1;;
  esac
done

if [[ "$MODE" == "web" ]]; then
  echo "==> Launching Streamlit dashboard on http://localhost:8501"
  echo "    (Press Ctrl+C to stop)"
  podman run --rm -p 8501:8501 "${IMAGE}"

elif [[ "$MODE" == "cli" ]]; then
  echo "==> Running terminal demo: scenario=${SCENARIO} steps=${STEPS} seed=${SEED}"
  podman run --rm -it "${IMAGE}" \
    python -m demo.marl_iotp_live.cli \
    --scenario "${SCENARIO}" \
    --steps "${STEPS}" \
    --seed "${SEED}"

else
  echo "Unknown mode: ${MODE}. Use --mode web or --mode cli"
  exit 1
fi
