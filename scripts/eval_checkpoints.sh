#!/bin/bash
# Evaluate every saved checkpoint of one run with MRPD's own ReTool eval harness
# (same prompt, sandbox and grader the MRPD paper numbers were produced with).
#
#   MRPD_ROOT=/work/MRPD bash scripts/eval_checkpoints.sh /work/runs/onpolicyness/sync_rollout-logprobs_s1234
#
# For each finished FSDP checkpoint <run>/iter_XXXXXXX (meta.json present):
#   1. convert it to HF with miles' tools/convert_fsdp_to_hf.py into <run>/iter_XXXXXXX/hf
#   2. serve it with SGLang and run MRPD's scripts/eval/math.sh on the six math sets
#   3. results -> <run>/eval/iter_XXXXXXX/hf/<dataset>/summary.json (already-evaluated steps are skipped)
#   4. delete the HF copy unless KEEP_HF=1 (the FSDP checkpoint stays)
#
# Run it in a separate container on GPUs that no training run uses, so eval never enters any run's
# wall-clock. Needs: the miles image, `pip install math-verify latex2sympy2_extended`, network access to
# the HF hub (datasets baohao/<name>), and all 8 GPUs of the node (MRPD defaults to SGLang dp=8).
set -euo pipefail

RUN_DIR=$(cd "${1:?usage: eval_checkpoints.sh <run_dir>}" && pwd)
MRPD_ROOT=${MRPD_ROOT:?"set MRPD_ROOT to a checkout of github.com/Yueeeeeeee/MRPD"}
MILES_ROOT=${MILES_ROOT:-/root/miles}
ORIGIN_HF_DIR=${ORIGIN_HF_DIR:-/work/ckpt/Math_Qwen3-4B-Instruct-2507_SFT}
KEEP_HF=${KEEP_HF:-0}
# MRPD's eval sandbox inherits this environment. Without it, OpenBLAS reserves per-core buffers at
# import and the child's 4 GB RLIMIT_AS turns every later allocation (any sympy call) into MemoryError
# on many-core nodes. Same setting as the training sandbox (retool_miles/sandbox.py).
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export DATASETS=${DATASETS:-"aime24 aime25 amc23 minerva_math olympiadbench math500"}

shopt -s nullglob
for meta in "${RUN_DIR}"/iter_*/meta.json; do
    ckpt=$(dirname "${meta}")
    iter=$(basename "${ckpt}")
    out="${RUN_DIR}/eval/${iter}"

    done_all=1
    for ds in ${DATASETS}; do
        [ -f "${out}/hf/${ds}/summary.json" ] || done_all=0
    done
    if [ "${done_all}" = 1 ]; then
        echo "skip ${iter}: already evaluated"
        continue
    fi

    echo "=== ${iter}"
    if [ ! -f "${ckpt}/hf/config.json" ]; then
        python "${MILES_ROOT}/tools/convert_fsdp_to_hf.py" \
            --input-dir "${ckpt}" --output-dir "${ckpt}/hf" --origin-hf-dir "${ORIGIN_HF_DIR}"
    fi
    EVAL_OUTPUT_ROOT="${out}" bash "${MRPD_ROOT}/scripts/eval/math.sh" "${ckpt}/hf"
    if [ "${KEEP_HF}" != 1 ]; then
        rm -rf "${ckpt}/hf"
    fi
done
