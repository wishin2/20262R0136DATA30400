#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
: "${DATA_DIR:?Set DATA_DIR to the instructor dataset directory}"
exec_python="${PYTHON_BIN:-python}"
student_id="${STUDENT_ID:-2022190302}"
"$exec_python" -u run_bm25.py --data-dir "$DATA_DIR" --output-dir artifacts/bm25_baseline --index-dir artifacts/bm25_index --student-id "$student_id"
"$exec_python" -u run_dense.py --data-dir "$DATA_DIR" --split-file artifacts/bm25_baseline/split.json --output-dir artifacts/dense_baseline --cache-dir artifacts/dense_cache --student-id "$student_id"
"$exec_python" -u prepare_ranking.py --data-dir "$DATA_DIR" --student-id "$student_id"
"$exec_python" -u train_ranker.py --data-dir "$DATA_DIR"
"$exec_python" -u predict_ranker.py --data-dir "$DATA_DIR" --student-id "$student_id"
