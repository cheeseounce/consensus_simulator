#!/usr/bin/env bash
set -euo pipefail
uv sync --locked
uv run --locked python --version
uv run --locked python main.py
uv run --locked python -m unittest discover -s tests -v
uv run --locked python training/train.py --dry-run
echo "Environment and local consensus-message pipeline checks passed."
