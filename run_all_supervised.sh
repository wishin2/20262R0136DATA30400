#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
: "${DATA_DIR:?Set DATA_DIR to the instructor dataset directory}"
bash run_all.sh
"${PYTHON_BIN:-python}" -u tune_fusion.py --data-dir "$DATA_DIR" --student-id "${STUDENT_ID:-2022190302}"
bash run_supervised.sh
