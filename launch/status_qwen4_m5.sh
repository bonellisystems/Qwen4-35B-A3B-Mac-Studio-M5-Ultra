#!/usr/bin/env zsh
set -euo pipefail
ROUTER_PORT="${QWEN4_ROUTER_PORT:-8895}"
echo "=== Router Health (:${ROUTER_PORT}) ==="
curl -sf "http://127.0.0.1:${ROUTER_PORT}/health" || echo "DOWN"
echo ""
echo "=== Models ==="
curl -sf "http://127.0.0.1:${ROUTER_PORT}/v1/models" || echo "DOWN"
echo ""
