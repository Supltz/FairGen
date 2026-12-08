#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="$ROOT_DIR/logs"
mkdir -p "$LOG_DIR"

run_direction() {
  local source="$1"
  local target="$2"
  local log_file="$LOG_DIR/train_${source}_to_${target}_overall_accuracy.log"

  echo "Running train.py with source=${source} target=${target}"
  nohup python "$ROOT_DIR/train.py" \
    --source_dataset "$source" \
    --target_dataset "$target" \
    >"$log_file" 2>&1 &
  local pid=$!
  echo "Started PID ${pid}; logging to ${log_file}"
  wait "$pid"
}

# run_direction "celeba" "facet"
# run_direction "facet" "celeba"
# run_direction "rafdb" "affectnet"
run_direction "affectnet" "rafdb"

echo "All sequential training runs completed."
