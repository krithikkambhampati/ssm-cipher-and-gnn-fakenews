#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs/part1
uv run python -m src.part1.check_scan "$@" 2>&1 | tee "logs/part1/check_triton.log"
