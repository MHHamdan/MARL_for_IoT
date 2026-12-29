#!/usr/bin/env bash
# Run the MARL-IoTP local pygame visualizer (conference main demo).
#
# Usage:
#   bash scripts/run_marl_iotp_visualizer.sh
#   bash scripts/run_marl_iotp_visualizer.sh --scenario illustrative_congestion --policy greedy
#   bash scripts/run_marl_iotp_visualizer.sh --fps 12 --steps 400 --seed 7

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

SCENARIO="${MARL_SCENARIO:-paper_default}"
POLICY="${MARL_POLICY:-coordinated}"
FPS="${MARL_FPS:-8}"
SEED="${MARL_SEED:-42}"
STEPS="${MARL_STEPS:-280}"

# Forward any extra CLI args (--scenario, --fps, etc.)
python -m demo.marl_iotp_live.visualizer \
    --scenario "$SCENARIO" \
    --policy   "$POLICY"   \
    --fps      "$FPS"      \
    --seed     "$SEED"     \
    --steps    "$STEPS"    \
    "$@"
