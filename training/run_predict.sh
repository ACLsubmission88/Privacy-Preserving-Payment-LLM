#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [ "$#" -ne 1 ]; then echo 'Usage: bash training/run_predict.sh PATH_TO_PREDICTION_YAML' >&2; exit 2; fi
llamafactory-cli train "$1"
