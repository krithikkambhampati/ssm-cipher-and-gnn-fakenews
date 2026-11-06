#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs/part2
uv run python -m src.part2.train "$@" 2>&1 | tee "logs/part2/test_gnn.log"
