#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
: "${DATA_DIR:?Set DATA_DIR to the instructor dataset directory}"
exec_python="${PYTHON_BIN:-python}"
"$exec_python" -u prepare_ranker_adaptation.py --data-dir "$DATA_DIR"
"$exec_python" -u run_ranker_adaptation.py --mode train --data-dir "$DATA_DIR"
"$exec_python" -u run_ranker_adaptation.py --mode predict --data-dir "$DATA_DIR" --student-id "${STUDENT_ID:-2022190302}"
