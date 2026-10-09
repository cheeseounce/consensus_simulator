#!/usr/bin/env bash
set -euo pipefail
python deployment/serve_models.py "$@"
