#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
: "${DATA_DIR:?Set DATA_DIR to the instructor dataset directory}"
exec_python="${PYTHON_BIN:-python}"
student_id="${STUDENT_ID:-2022190302}"
"$exec_python" -u supervised_retrieval.py --mode train --data-dir "$DATA_DIR" --output-dir artifacts/retriever_training
"$exec_python" -u supervised_retrieval.py --mode predict --data-dir "$DATA_DIR" --output-dir artifacts/dense_supervised --student-id "$student_id"
"$exec_python" -u rerank_supervised.py --data-dir "$DATA_DIR" --predict-test --student-id "$student_id"
