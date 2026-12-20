#!/bin/bash
# Evaluate every saved checkpoint of one run with MRPD's own ReTool eval harness
# (same prompt, sandbox and grader the MRPD paper numbers were produced with).
#
#   MRPD_ROOT=/work/MRPD bash scripts/eval_checkpoints.sh /work/runs/onpolicyness/sync_rollout-logprobs_s1234
#
# FSDP runs, for each finished checkpoint <run>/iter_XXXXXXX (meta.json present):
#   1. convert it to HF with miles' tools/convert_fsdp_to_hf.py into <run>/iter_XXXXXXX/hf
#   2. serve it with SGLang and run MRPD's scripts/eval/math.sh on the six math sets
#   3. results -> <run>/eval/iter_XXXXXXX/hf/<dataset>/summary.json (already-evaluated steps are skipped)
#   4. delete the HF copy unless KEEP_HF=1 (the FSDP checkpoint stays)
# Megatron runs: the BF16 HF exports in <run>/hf/rollout_*, with the BF16 SFT config; same result layout,
# labelled by optimizer steps (rollout id + 1) so both backends line up.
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

# $1 = step label iter_XXXXXXX (optimizer steps done), $2 = an HF directory to serve.
# Results: <run>/eval/<label>/hf/<dataset>/summary.json; MRPD names the output after the served
# directory's basename, which is "hf" for both layouts below.
already_done() {
    local out="${RUN_DIR}/eval/$1"
    for ds in ${DATASETS}; do
        [ -f "${out}/hf/${ds}/summary.json" ] || return 1
    done
    return 0
}

# FSDP runs: <run>/iter_XXXXXXX/{model,meta.json} -> convert to <run>/iter_XXXXXXX/hf, evaluate, clean up.
for meta in "${RUN_DIR}"/iter_*/meta.json; do
    ckpt=$(dirname "${meta}")
    label=$(basename "${ckpt}")
    if already_done "${label}"; then echo "skip ${label}: already evaluated"; continue; fi
    echo "=== ${label} (fsdp)"
    if [ ! -f "${ckpt}/hf/config.json" ]; then
        python "${MILES_ROOT}/tools/convert_fsdp_to_hf.py" \
            --input-dir "${ckpt}" --output-dir "${ckpt}/hf" --origin-hf-dir "${ORIGIN_HF_DIR}"
    fi
    EVAL_OUTPUT_ROOT="${RUN_DIR}/eval/${label}" bash "${MRPD_ROOT}/scripts/eval/math.sh" "${ckpt}/hf"
    if [ "${KEEP_HF}" != 1 ]; then rm -rf "${ckpt}/hf"; fi
done

# Megatron runs: --save-hf writes <run>/hf/rollout_RRRRRRR (rollout id R, i.e. R+1 optimizer steps).
# The export copies config.json from --hf-checkpoint, which for fp8 rollout is the FP8 copy: its
# quantization_config would make SGLang read the BF16 weights as FP8. Every arm is evaluated as the
# BF16 model it trained, so the BF16 SFT config replaces it.
for done_marker in "${RUN_DIR}"/hf/rollout_*/.complete; do
    hf=$(dirname "${done_marker}")
    rid=$((10#$(basename "${hf}" | sed 's/^rollout_//')))
    label=$(printf "iter_%07d" $((rid + 1)))
    if already_done "${label}"; then echo "skip ${label}: already evaluated"; continue; fi
    echo "=== ${label} (megatron, ${hf})"
    serve="${RUN_DIR}/eval_hf/${label}/hf"   # basename must be "hf" (see above)
    mkdir -p "${serve}"
    ln -sf "${hf}"/*.safetensors "${serve}/"
    [ -f "${hf}/model.safetensors.index.json" ] && ln -sf "${hf}/model.safetensors.index.json" "${serve}/"
    for f in "${ORIGIN_HF_DIR}"/*.json "${ORIGIN_HF_DIR}"/merges.txt; do
        case "$(basename "$f")" in model.safetensors.index.json) continue;; esac
        cp "$f" "${serve}/"
    done
    EVAL_OUTPUT_ROOT="${RUN_DIR}/eval/${label}" bash "${MRPD_ROOT}/scripts/eval/math.sh" "${serve}"
    rm -rf "${RUN_DIR}/eval_hf/${label}"
done
