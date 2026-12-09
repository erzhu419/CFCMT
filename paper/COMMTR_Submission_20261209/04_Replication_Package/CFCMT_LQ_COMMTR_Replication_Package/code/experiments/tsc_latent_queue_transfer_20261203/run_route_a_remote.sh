#!/usr/bin/env bash
set -euo pipefail

MODE=${1:-inner}
STAGE=${2:-all_pilot}
WORK_BASE="${HOME}/scheduleurm_work"
DATA_DIR=${3:-${WORK_BASE}/CFCMT_route_a_latent_queue_20261203/data}
WORKERS=${5:-12}
EVAL_SPLIT=${6:-dev}
P_CV=${7:-0.10}
CONTROL_LAW_JSON=${8:-}
ADAPT_DRAW_INDEX=${ADAPT_DRAW_INDEX:--1}
EXPANDED_VIRGIN_COUNT=${EXPANDED_VIRGIN_COUNT:-0}
FROZEN_RL_JSON=${FROZEN_RL_JSON:-}
CONFIRMATION_MODE=${CONFIRMATION_MODE:-none}
POLICIES=${POLICIES:-}
PCV_TAG=$(awk -v p="$P_CV" 'BEGIN { printf "p%d", int(p*100 + 0.5) }')
RESULT_DIR=${4:-${WORK_BASE}/CFCMT_route_a_latent_queue_20261203/results/${EVAL_SPLIT}_${CONFIRMATION_MODE}_${PCV_TAG}_d${ADAPT_DRAW_INDEX}}

mkdir -p "$DATA_DIR/logs" "$RESULT_DIR"

if [[ "$MODE" == "daemon_wait" ]]; then
    LOG="$DATA_DIR/logs/route_a_${STAGE}_${EVAL_SPLIT}_${PCV_TAG}_d${ADAPT_DRAW_INDEX}.log"
    rm -f "$LOG"
    nohup bash "$0" inner "$STAGE" "$DATA_DIR" "$RESULT_DIR" "$WORKERS" "$EVAL_SPLIT" "$P_CV" "$CONTROL_LAW_JSON" > "$LOG" 2>&1 < /dev/null &
    PID=$!
    echo "STARTED_PID=$PID LOG=$LOG DATA_DIR=$DATA_DIR RESULT_DIR=$RESULT_DIR"
    sleep 1
    set +e
    tail --pid="$PID" -n +1 -f "$LOG"
    wait "$PID"
    EXIT_CODE=$?
    exit "$EXIT_CODE"
fi

SCRIPT_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CODE_ROOT="${CODE_ROOT:-$SCRIPT_REPO_ROOT}"
PILOT_ROOT="${PILOT_ROOT:-${WORK_BASE}/CFCMT_partial_cv_pilot_20261118}"

# Preserve paths relative to the caller before changing to the checkout.
[[ "$DATA_DIR" == /* ]] || DATA_DIR="$PWD/$DATA_DIR"
[[ "$RESULT_DIR" == /* ]] || RESULT_DIR="$PWD/$RESULT_DIR"
[[ "$PILOT_ROOT" == /* ]] || PILOT_ROOT="$PWD/$PILOT_ROOT"
if [[ -n "$CONTROL_LAW_JSON" && "$CONTROL_LAW_JSON" != /* ]]; then
    CONTROL_LAW_JSON="$PWD/$CONTROL_LAW_JSON"
fi
if [[ -n "$FROZEN_RL_JSON" && "$FROZEN_RL_JSON" != /* ]]; then
    FROZEN_RL_JSON="$PWD/$FROZEN_RL_JSON"
fi
cd "$CODE_ROOT"
CODE_ROOT="$PWD"

# Pin SUMO 1.22.0 by default for exact parity with frozen MPLight-CV ep16;
# override CFCMT_EXPECTED_SUMO_VERSION="" explicitly for standalone SUMO 1.25 sweeps.
export CFCMT_EXPECTED_SUMO_VERSION="${CFCMT_EXPECTED_SUMO_VERSION-1.22.0}"

# Node-portable SUMO + Python 3.10 runtime resolution (supports jtl110gpu2, jtl110gpu,
# jtl311linux, and HPC node001-node006 without require_node pinning).
if [[ -x "${WORK_BASE}/CFCMT_V93_exact_reference_20261031/python/bin/python3.10" ]]; then
    REF_ROOT="${WORK_BASE}/CFCMT_V93_exact_reference_20261031"
    export PYTHONPATH="${CODE_ROOT}:${REF_ROOT}/runtime"
    export LD_LIBRARY_PATH="${REF_ROOT}/python/lib"
    export SUMO_HOME="${REF_ROOT}/runtime/sumo"
    export PATH="${REF_ROOT}/runtime/bin:/usr/bin:/bin"
    PY="${REF_ROOT}/python/bin/python3.10"
elif [[ -x "${WORK_BASE}/CFCMT_partial_cv_review_independent_20261120/runtime/python/bin/python3.10" ]]; then
    REF_ROOT="${WORK_BASE}/CFCMT_partial_cv_review_independent_20261120/runtime"
    export PYTHONPATH="${CODE_ROOT}:${REF_ROOT}/runtime"
    export LD_LIBRARY_PATH="${REF_ROOT}/python/lib"
    export SUMO_HOME="${REF_ROOT}/runtime/sumo"
    export PATH="${REF_ROOT}/runtime/bin:/usr/bin:/bin"
    PY="${REF_ROOT}/python/bin/python3.10"
elif [[ -x "${WORK_BASE}/conda_envs/sumo-lstm-py310/bin/python" ]]; then
    CONDA_ENV="${WORK_BASE}/conda_envs/sumo-lstm-py310"
    export PYTHONPATH="${CODE_ROOT}"
    export PATH="${CONDA_ENV}/bin:/usr/local/bin:/usr/bin:/bin"
    PY="${CONDA_ENV}/bin/python"
else
    echo "ERROR: No supported libsumo + sklearn Python runtime found under ${WORK_BASE}" >&2
    exit 1
fi

export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export CFCMT_SUMO_SCRATCH_DIR=/dev/shm
export TMPDIR=/dev/shm

STAGED="${PILOT_ROOT}/phase0/staged_scenarios"
SOURCES="${PILOT_ROOT}/source_scenarios"
EXT="${PILOT_ROOT}/ext_targets"

if [[ "$STAGE" == "stage0_dev" ]]; then
    exec "$PY" -m experiments.tsc_latent_queue_transfer_20261203.stage0_dev_diagnostic \
        --data-dir "$DATA_DIR" \
        --result-dir "$RESULT_DIR" \
        --staged-scenarios-dir "$STAGED" \
        --ext-targets-dir "$EXT" \
        --p-cv "$P_CV" \
        --workers "$WORKERS" \
        --enable-resume
fi

EXTRA_ARGS=()
if [[ -n "$CONTROL_LAW_JSON" ]]; then
    EXTRA_ARGS+=(--control-law-json "$CONTROL_LAW_JSON")
fi
if [[ -n "$FROZEN_RL_JSON" ]]; then
    EXTRA_ARGS+=(--frozen-rl-json "$FROZEN_RL_JSON")
fi
if [[ -n "$CONFIRMATION_MODE" && "$CONFIRMATION_MODE" != "none" ]]; then
    EXTRA_ARGS+=(--confirmation-mode "$CONFIRMATION_MODE")
fi
if [[ -n "$POLICIES" ]]; then
    EXTRA_ARGS+=(--policies "$POLICIES")
fi

exec "$PY" -m experiments.tsc_latent_queue_transfer_20261203.route_a_pipeline \
    --stage "$STAGE" \
    --data-dir "$DATA_DIR" \
    --result-dir "$RESULT_DIR" \
    --staged-scenarios-dir "$STAGED" \
    --source-scenarios-dir "$SOURCES" \
    --ext-targets-dir "$EXT" \
    --workers "$WORKERS" \
    --eval-split "$EVAL_SPLIT" \
    --p-cv "$P_CV" \
    --adapt-draw-index "$ADAPT_DRAW_INDEX" \
    --expanded-virgin-count "$EXPANDED_VIRGIN_COUNT" \
    --enable-resume \
    "${EXTRA_ARGS[@]}"
