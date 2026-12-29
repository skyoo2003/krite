#!/usr/bin/env bash
# Lints and tests the training code (training/).
set -euo pipefail
cd "$(dirname "$0")/../training"
uv run --quiet ruff check .
uv run --quiet ruff format --check .
uv run --quiet pytest -q
echo "train ok"
