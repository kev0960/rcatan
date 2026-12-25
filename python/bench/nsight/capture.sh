#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs/nsight
report="logs/nsight/ppo-$(date +%Y%m%d-%H%M%S)"
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
    --cuda-event-trace=false --capture-range=cudaProfilerApi \
    --capture-range-end=stop --kill=none --output="$report" \
    .venv/bin/python -m bench.nsight "$@"
printf 'Inspect the timeline with nsys-ui %s.nsys-rep\n' "$report"
