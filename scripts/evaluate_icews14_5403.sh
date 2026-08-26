#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-}"
GPU_ID="${GPU_ID:-0}"
PYTHON_BIN="${PYTHON_BIN:-python}"
CHECKPOINT="${CHECKPOINT:-${ROOT_DIR}/checkpoints/dyhist_icews14_5403.pt}"
OUT_ROOT="${OUT_ROOT:-${ROOT_DIR}/outputs}"

if [[ -z "${DATA_ROOT}" || ! -d "${DATA_ROOT}/ICEWS14" ]]; then
  echo "Set DATA_ROOT to a directory containing ICEWS14/." >&2
  exit 1
fi
if [[ ! -f "${CHECKPOINT}" ]]; then
  echo "Checkpoint not found: ${CHECKPOINT}" >&2
  exit 1
fi

source "${ROOT_DIR}/configs/dyhist_icews14_5403.sh"
mkdir -p "${OUT_ROOT}/ICEWS14"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"

"${PYTHON_BIN}" "${ROOT_DIR}/src/main.py" \
  -d ICEWS14 --test --gpu 0 \
  --model-file "${CHECKPOINT}" --load-strict \
  --his-graph-inv-dir "${DATA_ROOT}/ICEWS14/his_graph_inv" \
  --variant SEMW_c10_dual_rlfix_qaware_monitor \
  --eval-jsonl "${OUT_ROOT}/ICEWS14/icews14_test.jsonl" \
  "${COMMON_ARGS[@]}" "${METHOD_ARGS[@]}"
