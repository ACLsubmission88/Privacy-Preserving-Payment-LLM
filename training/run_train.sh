#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in plain|plain_pre|sff31|sff31_pre) ;; *) echo 'Usage: bash training/run_train.sh CONDITION' >&2; exit 2;; esac
llamafactory-cli train "configs/table2/$1.yaml"
