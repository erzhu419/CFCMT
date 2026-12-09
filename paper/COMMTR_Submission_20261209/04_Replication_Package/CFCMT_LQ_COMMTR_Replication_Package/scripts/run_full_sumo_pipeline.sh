#!/usr/bin/env bash
# End-to-end SUMO 1.22.0 replication launcher for CFCMT-LQ (uses bundled data/sumo_scenarios/)
set -euo pipefail

PKG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
P_CV="0.10"
WORKERS="8"
EVAL_SPLIT="virgin"
CONFIRM_MODE="main_20seed"
WORK_DIR="${PKG_ROOT}/work_run"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --p-cv) P_CV="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --eval-split) EVAL_SPLIT="$2"; shift 2 ;;
    --confirmation-mode) CONFIRM_MODE="$2"; shift 2 ;;
    --work-dir) WORK_DIR="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

export PYTHONPATH="${PKG_ROOT}/code:${PYTHONPATH:-}"
DATA_DIR="${WORK_DIR}/data"
RESULT_DIR="${WORK_DIR}/results"
SCEN_DIR="${PKG_ROOT}/data/sumo_scenarios"

mkdir -p "${DATA_DIR}" "${RESULT_DIR}"

echo "[CFCMT-LQ Replication] SUMO version check:"
sumo --version | head -n 2

echo "[CFCMT-LQ Replication] Running full pipeline (p_cv=${P_CV}, split=${EVAL_SPLIT}, mode=${CONFIRM_MODE}, workers=${WORKERS})"
python3 -m experiments.tsc_latent_queue_transfer_20261203.route_a_pipeline \
  --stage all \
  --p-cv "${P_CV}" \
  --eval-split "${EVAL_SPLIT}" \
  --confirmation-mode "${CONFIRM_MODE}" \
  --workers "${WORKERS}" \
  --data-dir "${DATA_DIR}" \
  --result-dir "${RESULT_DIR}" \
  --staged-scenarios-dir "${SCEN_DIR}/staged_scenarios" \
  --source-scenarios-dir "${SCEN_DIR}/source_scenarios" \
  --ext-targets-dir "${SCEN_DIR}/ext_targets" \
  --enable-resume

echo "[CFCMT-LQ Replication] Done. Results saved to ${RESULT_DIR}"
