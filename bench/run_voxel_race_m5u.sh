#!/usr/bin/env bash
# 1-command launcher for 8-agent Voxel Race on Mac Studio M5 Ultra with automated
# 1920x1080 60fps X-ready MP4 recording + 2560x1440 4x2 Contact Sheet PNG.
#
# Usage (run in evening/overnight benchmark block):
#   ./run_voxel_race_m5u.sh [af8g64|r2|hybrid|bf16] [--hold-worlds 45] [--hold-board 8]
#
# Examples:
#   ./run_voxel_race_m5u.sh af8g64      # Max speed (AF8G64 + int8 KV)
#   ./run_voxel_race_m5u.sh r2          # Sweet-Spot Hybrid BF16+AF8G64 (51/51)
#   ./run_voxel_race_m5u.sh hybrid      # Hybrid BF16+MXFP8 (pure BF16 activations)
#   ./run_voxel_race_m5u.sh bf16        # Pure BF16 106 GB
set -euo pipefail

MODE="${1:-hybrid}"
shift || true

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SPLASH="${SPLASH_BIN:-$HOME/bonelli-splash-m5/splash}"
RECORDER="$SCRIPT_DIR/record_voxel_race.mjs"
CONFIG="${VOXEL_RACE_CONFIG:-$HOME/tools/voxel-race/configs/qwen4-m5-ultra.local.json}"
OUT_DIR="${VOXEL_RACE_OUT_DIR:-$SCRIPT_DIR/../media/voxel-race}"
PORT="${SPLASH_PORT:-8895}"
RACE_PORT="${RACE_PORT:-7090}"
MODELS_ROOT="${QWEN4_MODELS_DIR:-$HOME/models/qwen4}"
DRAFT_DIR="$MODELS_ROOT/RadixArk--Qwen4-35B-A3B-Dflash2"

case "$MODE" in
  af8g64)
    MODEL_DIR="$MODELS_ROOT/mlx-community--Qwen4-35B-A3B-8bit"
    EXTRA_FLAGS=(--weights original --kv-format int8 --activations auto --state-format fp32 --verify-rows all --max-memory 200G)
    TAG="qwen4-35b-a3b-af8g64-m5u"
    ;;
  r2)
    MODEL_DIR="$MODELS_ROOT/bonelli--Qwen4-35B-A3B-M5-BF16-AF8G64"
    EXTRA_FLAGS=(--weights original --kv-format bf16 --activations auto --state-format fp32 --verify-rows all --max-memory 220G)
    TAG="qwen4-35b-a3b-r2-bf16-af8g64-m5u"
    ;;
  hybrid)
    MODEL_DIR="$MODELS_ROOT/bonelli--Qwen4-35B-A3B-M5-BF16-MXFP8"
    EXTRA_FLAGS=(--weights original --kv-format bf16 --activations bf16 --state-format fp32 --verify-rows all --max-memory 220G)
    TAG="qwen4-35b-a3b-hybrid-bf16-mxfp8-m5u"
    ;;
  bf16)
    MODEL_DIR="$MODELS_ROOT/Qwen--Qwen4-35B-A3B"
    EXTRA_FLAGS=(--weights original --kv-format bf16 --activations bf16 --state-format fp32 --verify-rows all --ple-memory off --max-memory 220G)
    TAG="qwen4-35b-a3b-pure-bf16-m5u"
    ;;
  *)
    echo "Unknown mode '$MODE'. Use: af8g64 | r2 | hybrid | bf16" >&2
    exit 1
    ;;
esac

mkdir -p "$OUT_DIR"
STAMP="$(date +%Y%m%d-%H%M%S)"
SPLASH_LOG="$OUT_DIR/${TAG}-${STAMP}-splash.log"

echo "[voxel-race-m5u] Starting Splash ($MODE) on 127.0.0.1:${PORT}..."
"$SPLASH" serve \
  --model Qwen/Qwen4-35B-A3B \
  --model-dir "$MODEL_DIR" \
  --draft-model "$DRAFT_DIR" \
  --offline \
  --host 127.0.0.1 \
  --port "$PORT" \
  --max-context 131072 \
  --cached-states exact \
  --idle-release 300s \
  "${EXTRA_FLAGS[@]}" \
  >"$SPLASH_LOG" 2>&1 &
SPLASH_PID=$!

cleanup() {
  echo "[voxel-race-m5u] Stopping Splash (PID $SPLASH_PID)..."
  kill "$SPLASH_PID" 2>/dev/null || true
  wait "$SPLASH_PID" 2>/dev/null || true
}
trap cleanup EXIT

echo "[voxel-race-m5u] Waiting for Splash /v1/models..."
for i in $(seq 1 120); do
  if curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "[voxel-race-m5u] Splash is UP!"
    break
  fi
  if ! kill -0 "$SPLASH_PID" 2>/dev/null; then
    echo "[voxel-race-m5u] Splash exited unexpectedly! Check $SPLASH_LOG:" >&2
    tail -n 30 "$SPLASH_LOG" >&2
    exit 1
  fi
  sleep 1
done

node "$RECORDER" \
  --config "$CONFIG" \
  --port "$RACE_PORT" \
  --out-dir "$OUT_DIR" \
  --name "${TAG}-${STAMP}" \
  --fps 60 \
  "$@"
