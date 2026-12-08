#!/usr/bin/env bash
set -euo pipefail

python test.py --eval_model ours --source_dataset celeba --target_dataset facet
python test.py --eval_model ours --source_dataset facet --target_dataset celeba
python test.py --eval_model ours --source_dataset rafdb --target_dataset affectnet
python test.py --eval_model ours --source_dataset affectnet --target_dataset rafdb
