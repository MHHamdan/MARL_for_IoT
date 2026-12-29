#!/usr/bin/env bash
# Run the MARL-IoTP browser-backup Dash app.
#
# Usage:
#   bash scripts/run_marl_iotp_dash.sh
#   bash scripts/run_marl_iotp_dash.sh --scenario illustrative_congestion --port 8051
#   MARL_HOST=172.24.50.21 bash scripts/run_marl_iotp_dash.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

SCENARIO="${MARL_SCENARIO:-paper_default}"
POLICY="${MARL_POLICY:-coordinated}"
SEED="${MARL_SEED:-42}"
STEPS="${MARL_STEPS:-200}"
PORT="${MARL_PORT:-8050}"
HOST="${MARL_HOST:-0.0.0.0}"

echo "[MARL-IoTP] Dash starting on http://${HOST}:${PORT}/"

python -m demo.marl_iotp_live.dash_app \
    --scenario "$SCENARIO" \
    --policy   "$POLICY"   \
    --seed     "$SEED"     \
    --steps    "$STEPS"    \
    --port     "$PORT"     \
    --host     "$HOST"     \
    "$@"
