#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs/part1
ARCHS=("$@")
if [ ${#ARCHS[@]} -eq 0 ]; then
  ARCHS=(transformer mamba deltanet hybrid)
fi
PUSH_ARGS=(--push)
if [ "${NO_PUSH:-0}" = "1" ]; then
  PUSH_ARGS=()
fi
for arch in "${ARCHS[@]}"; do
  uv run python -m src.part1.train --config "config/part1/${arch}.yaml" --scan "${SCAN:-torch}" "${PUSH_ARGS[@]}" 2>&1 | tee "logs/part1/train_${arch}.log"
done
