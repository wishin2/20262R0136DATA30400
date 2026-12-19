#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
: "${DATA_DIR:?Set DATA_DIR to the instructor dataset directory}"
export PYTHON_BIN="${PYTHON_BIN:-python}"
export STUDENT_ID="${STUDENT_ID:-2022190302}"
# Fresh training run only: existing experiment folders must not be overwritten.
bash run_all_adaptation.sh
bash run_final_fusion.sh
