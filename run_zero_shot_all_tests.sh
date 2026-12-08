#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="$ROOT_DIR/logs"
mkdir -p "$LOG_DIR"

DATASETS=(
  celeba
  facet
  rafdb
  affectnet
)

for dataset in "${DATASETS[@]}"; do
  log_file="$LOG_DIR/test_zero_shot_${dataset}_overall_accuracy.log"
  echo "Running zero-shot test: ${dataset} | overall_accuracy"
  nohup python "$ROOT_DIR/test.py" \
    --dataset "$dataset" \
    --eval_model zero_shot \
    >"$log_file" 2>&1 &
  pid=$!
  wait "$pid"
done

echo "All zero-shot tests completed."
