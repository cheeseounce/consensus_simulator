#!/usr/bin/env bash
set -euo pipefail

# Fully local, reproducible closed loop. Optional LLM/GPU stages are explicit.
python pipeline.py local --rounds "${ROUNDS:-6}"

if [[ "${RUN_LLM_PIPELINE:-0}" == "1" ]]; then
  python pipeline.py generate --candidates_per_prompt "${CANDIDATES_PER_PROMPT:-2}"
  python pipeline.py evaluate
  python pipeline.py preferences
  python pipeline.py train
else
  echo "Local pipeline complete. Set RUN_LLM_PIPELINE=1 to opt into generation and DPO training."
fi
