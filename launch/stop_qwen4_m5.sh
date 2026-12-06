#!/usr/bin/env zsh
set -euo pipefail
cd "$(dirname "$0")/.."
for pf in logs/router.pid logs/splash-loop-t3.pid logs/splash-loop-t2.pid logs/splash-d1.pid; do
  if [ -f "$pf" ]; then
    pid="$(cat "$pf" 2>/dev/null || true)"
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
    fi
    rm -f "$pf"
  fi
done
echo "Stopped Qwen4 M5 Ultra services."
