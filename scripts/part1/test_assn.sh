#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs/part1
uv run python -m src.part1.infer "$@" 2>&1 | tee "logs/part1/test_assn.log"
