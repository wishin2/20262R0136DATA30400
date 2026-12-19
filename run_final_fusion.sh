#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
: "${DATA_DIR:?Set DATA_DIR to the instructor dataset directory}"
"${PYTHON_BIN:-${PYTHON:-python}}" -u tune_fusion.py \
  --data-dir "$DATA_DIR" \
  --ranker-run artifacts/ranker_adapted \
  --dense-run artifacts/dense_supervised \
  --bm25-run artifacts/bm25_baseline \
  --ranking-data artifacts/ranking_adapted_data \
  --output-dir artifacts/fusion_final \
  --student-id "${STUDENT_ID:-2022190302}" \
  --min-gain 0.002
