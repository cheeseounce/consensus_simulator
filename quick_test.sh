#!/usr/bin/env bash
set -euo pipefail
python --version
python -m unittest discover -s tests -v
python main.py list-mods
python training/train.py --dry-run
echo "Environment and local consensus-message pipeline checks passed."
