#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
: "${DATA_DIR:?Set DATA_DIR to the instructor dataset directory}"
bash run_all_supervised.sh
bash run_adaptation.sh
