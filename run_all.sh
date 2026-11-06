#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

uv sync

for split in train validation test; do
  for f in cipher cleaned; do
    if [ ! -f "data/part1/${split}/${f}.jsonl" ]; then
      echo "missing data/part1/${split}/${f}.jsonl" >&2
      exit 1
    fi
  done
done

if bash scripts/part1/check_triton.sh; then
  export SCAN=triton
else
  export SCAN=torch
fi
echo "mamba scan backend: ${SCAN}"

if [ "${PUSH:-0}" = "1" ]; then
  bash scripts/part2/test_gnn.sh --push
else
  bash scripts/part2/test_gnn.sh
fi

bash scripts/part1/test_training.sh

bash scripts/part1/test_assn.sh

if [ -f data/part1/heldout/cipher.jsonl ]; then
  bash scripts/part1/test_assn.sh --heldout
fi
