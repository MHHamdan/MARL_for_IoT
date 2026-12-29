#!/usr/bin/env bash
# Build the MARL-IoTP conference demo container image.
#
# Usage:
#   bash scripts/build_marl_iotp_demo.sh [IMAGE_TAG]
#
# Default tag: marl-iotp-demo

set -euo pipefail

IMAGE="${1:-marl-iotp-demo}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "==> Building MARL-IoTP demo image: ${IMAGE}"
echo "    Context: ${REPO_ROOT}"
echo ""

podman build \
  -f "${REPO_ROOT}/demo/marl_iotp_live/Containerfile" \
  -t "${IMAGE}" \
  "${REPO_ROOT}"

echo ""
echo "==> Build complete: ${IMAGE}"
echo ""
echo "Run Streamlit dashboard:"
echo "  podman run --rm -p 8501:8501 ${IMAGE}"
echo "  Open: http://localhost:8501"
echo ""
echo "Run terminal fallback:"
echo "  podman run --rm -it ${IMAGE} python -m demo.marl_iotp_live.cli --scenario illustrative_congestion --steps 120 --seed 42"
