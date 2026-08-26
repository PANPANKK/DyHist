#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: DATA_ROOT=/path/to/data GPU_ID=0 bash scripts/train.sh ICEWS14" >&2
  exit 1
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATASET="$1"
DATA_ROOT="${DATA_ROOT:-${ROOT_DIR}/data}"
GPU_ID="${GPU_ID:-0}"
PYTHON_BIN="${PYTHON_BIN:-python}"
CKPT_ROOT="${CKPT_ROOT:-${ROOT_DIR}/checkpoints}"
OUT_ROOT="${OUT_ROOT:-${ROOT_DIR}/outputs}"
RUN_NAME="${RUN_NAME:-dyhist_${DATASET}}"

source "${ROOT_DIR}/configs/dyhist_icews14_5403.sh"
mkdir -p "${CKPT_ROOT}/${DATASET}" "${OUT_ROOT}/${DATASET}"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"

"${PYTHON_BIN}" "${ROOT_DIR}/src/main.py" \
  -d "${DATASET}" --gpu 0 \
  --lr "${LR:-0.001}" --n-epochs "${N_EPOCHS:-80}" \
  --early-stop-patience "${PATIENCE:-8}" --evaluate-every "${EVALUATE_EVERY:-1}" \
  --seed "${SEED:-3407}" \
  --his-graph-inv-dir "${DATA_ROOT}/${DATASET}/his_graph_inv" \
  --variant "${RUN_NAME}" \
  --eval-jsonl "${OUT_ROOT}/${DATASET}/${RUN_NAME}.jsonl" \
  "${COMMON_ARGS[@]}" "${METHOD_ARGS[@]}"
