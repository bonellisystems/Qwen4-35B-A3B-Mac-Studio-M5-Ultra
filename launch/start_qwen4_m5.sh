#!/usr/bin/env zsh
# start_qwen4_m5.sh — Launch Co-Resident Qwen4-35B-A3B on Mac Studio M5 Ultra (512 GiB)
#   - Base d=1 (Splash 1.7.7 + MXFP8 + RadixArk DFlash2, BF16 KV/act, FP32 GDN, 1M ctx) on :8896
#   - Opt-In Neural Loop T=2 (Looped-Qwen4-35B-A3B mlx/default_t2, 56 layers) on :8897
#   - Unified Prefix-Aware Router + Nighttime Dreaming Trace Tap on :8895 (never touches :8890)
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL_DIR="${QWEN4_MODEL_DIR:-$HOME/models/qwen4/Duckets--Qwen4-35B-A3B-Splash-8bit}"
DRAFT_DIR="${QWEN4_DRAFT_DIR:-$HOME/models/qwen4/RadixArk--Qwen4-35B-A3B-Dflash2}"
LOOP_T2_DIR="${QWEN4_LOOP_T2_DIR:-$HOME/models/qwen4/Looped-Qwen4-35B-A3B/mlx/default_t2}"
LOOP_T3_DIR="${QWEN4_LOOP_T3_DIR:-$HOME/models/qwen4/Looped-Qwen4-35B-A3B/mlx/default_t3}"
PY="${QWEN4_PYTHON:-$HOME/tools/openllms-iq-venv/bin/python}"

ROUTER_PORT="${QWEN4_ROUTER_PORT:-8895}"
BASE_PORT="${QWEN4_BASE_PORT:-8896}"
LOOP_PORT="${QWEN4_LOOP_PORT:-8897}"
LOOP_T3_PORT="${QWEN4_LOOP_T3_PORT:-8898}"
VERIFY_ROWS="${QWEN4_VERIFY_ROWS:-all}"
THINKING_BUDGET="${QWEN4_THINKING_BUDGET:-28672}"
ENABLE_LOOP_T2="${QWEN4_ENABLE_LOOP_T2:-1}"
ENABLE_LOOP_T3="${QWEN4_ENABLE_LOOP_T3:-0}"
DREAM_STATE="${QWEN4_DREAM_STATE:-$HOME/qwen4-m5/dream_state}"

mkdir -p logs "$DREAM_STATE/traces"
./launch/stop_qwen4_m5.sh >/dev/null 2>&1 || true

wait_http() {
  local port="$1"
  for _ in $(seq 1 180); do
    if curl -sf -m 2 "http://127.0.0.1:${port}/health" >/dev/null || curl -sf -m 2 "http://127.0.0.1:${port}/ready" >/dev/null; then
      return 0
    fi
    /bin/sleep 1
  done
  return 1
}

echo "Starting Qwen4-35B-A3B base d=1 (Splash 1.7.7 lossless BF16 KV/act + FP32 GDN + DFlash2) on :${BASE_PORT}..."
nohup splash serve \
  --model Duckets/Qwen4-35B-A3B-Splash-8bit \
  --model-dir "$MODEL_DIR" \
  --draft-model "$DRAFT_DIR" \
  --served-model-name qwen4-35b-a3b \
  --host 127.0.0.1 --port "$BASE_PORT" --no-webui \
  --weights original --kv-format bf16 --state-format fp32 \
  --cached-states exact --activations bf16 \
  --ple-memory off --expert-memory off \
  --max-context 1048576 --verify-rows "$VERIFY_ROWS" \
  --thinking-token-budget "$THINKING_BUDGET" \
  --max-concurrent-requests 8 --queue-size 128 --idle-release off \
  --sampling-default temperature=1.0 \
  --sampling-default top_p=0.95 \
  --sampling-default top_k=20 \
  > logs/splash-d1.log 2>&1 &
echo $! > logs/splash-d1.pid
wait_http "$BASE_PORT" || { echo "ERROR: base d=1 failed"; tail -30 logs/splash-d1.log; exit 1; }
echo "  Base d=1 READY on :${BASE_PORT}"

LOOP_ARGS=()
if [ "$ENABLE_LOOP_T2" = "1" ] && [ -d "$LOOP_T2_DIR" ]; then
  echo "Starting co-resident Looped-Qwen4 T=2 (56 layers, mlx/default_t2) on :${LOOP_PORT}..."
  nohup splash serve \
    --model Duckets/Qwen4-35B-A3B-Splash-8bit \
    --model-dir "$MODEL_DIR" \
    --draft-model "$DRAFT_DIR" \
    --loop-adapter "$LOOP_T2_DIR" \
    --served-model-name qwen4-35b-a3b \
    --host 127.0.0.1 --port "$LOOP_PORT" --no-webui \
    --weights original --kv-format bf16 --state-format fp32 \
    --cached-states exact --activations bf16 \
    --ple-memory off --expert-memory off \
    --max-context 1048576 --verify-rows "$VERIFY_ROWS" \
    --max-concurrent-requests 8 --queue-size 128 --idle-release off \
    --sampling-default temperature=1.0 \
    --sampling-default top_p=0.95 \
    --sampling-default top_k=20 \
    > logs/splash-loop-t2.log 2>&1 &
  echo $! > logs/splash-loop-t2.pid
  wait_http "$LOOP_PORT" || { echo "ERROR: loop T=2 failed"; tail -30 logs/splash-loop-t2.log; exit 1; }
  echo "  Looped T=2 READY on :${LOOP_PORT}"
  LOOP_ARGS=(--loop-t2-url "http://127.0.0.1:${LOOP_PORT}" --loop-t2-model qwen4-35b-a3b)
fi

if [ "$ENABLE_LOOP_T3" = "1" ] && [ -d "$LOOP_T3_DIR" ]; then
  echo "Starting co-resident Looped-Qwen4 T=3 (72 layers, mlx/default_t3) on :${LOOP_T3_PORT}..."
  nohup splash serve \
    --model Duckets/Qwen4-35B-A3B-Splash-8bit \
    --model-dir "$MODEL_DIR" \
    --draft-model "$DRAFT_DIR" \
    --loop-adapter "$LOOP_T3_DIR" \
    --served-model-name qwen4-35b-a3b \
    --host 127.0.0.1 --port "$LOOP_T3_PORT" --no-webui \
    --weights original --kv-format bf16 --state-format fp32 \
    --cached-states exact --activations bf16 \
    --ple-memory off --expert-memory off \
    --max-context 1048576 --verify-rows "$VERIFY_ROWS" \
    --thinking-token-budget "$THINKING_BUDGET" \
    --max-concurrent-requests 8 --queue-size 128 --idle-release off \
    --sampling-default temperature=1.0 \
    --sampling-default top_p=0.95 \
    --sampling-default top_k=20 \
    > logs/splash-loop-t3.log 2>&1 &
  echo $! > logs/splash-loop-t3.pid
  wait_http "$LOOP_T3_PORT" || { echo "ERROR: loop T=3 failed"; tail -30 logs/splash-loop-t3.log; exit 1; }
  echo "  Looped T=3 READY on :${LOOP_T3_PORT}"
  LOOP_ARGS+=(--loop-t3-url "http://127.0.0.1:${LOOP_T3_PORT}" --loop-t3-model qwen4-35b-a3b)
fi

echo "Starting M5 Ultra Unified Looping & Dreaming Router on :${ROUTER_PORT}..."
nohup "$PY" -u router/qwen4_m5_router.py \
  --host 127.0.0.1 --port "$ROUTER_PORT" \
  --base-url "http://127.0.0.1:${BASE_PORT}" --base-model qwen4-35b-a3b \
  "${LOOP_ARGS[@]}" \
  --trace-dir "$DREAM_STATE/traces" \
  --dream-state-dir "$DREAM_STATE" \
  > logs/router.log 2>&1 &
echo $! > logs/router.pid
wait_http "$ROUTER_PORT" || { echo "ERROR: router failed"; tail -30 logs/router.log; exit 1; }

echo "READY at http://127.0.0.1:${ROUTER_PORT}/v1"
curl -sf "http://127.0.0.1:${ROUTER_PORT}/v1/models" | "$PY" -c 'import sys,json; print("Models:", [m["id"] for m in json.load(sys.stdin)["data"]])'
