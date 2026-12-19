#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
: "${DATA_DIR:?Set DATA_DIR to the instructor dataset directory}"
exec_python="${PYTHON_BIN:-python}"
"$exec_python" -u prepare_ranking.py --data-dir "$DATA_DIR"
"$exec_python" -u train_ranker.py --data-dir "$DATA_DIR"
"$exec_python" -u predict_ranker.py --data-dir "$DATA_DIR"
