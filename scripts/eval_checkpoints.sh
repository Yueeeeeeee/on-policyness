#!/bin/bash
# Evaluate every saved checkpoint of one run with MRPD's own ReTool eval harness
# (same prompt, sandbox and grader the MRPD paper numbers were produced with).
#
#   MRPD_ROOT=/work/MRPD bash scripts/eval_checkpoints.sh /work/runs/onpolicyness/sync_tis_s1234
#   (every run at once: scripts/eval_all.sh)
#
# FSDP runs, for each finished checkpoint <run>/iter_XXXXXXX (meta.json present):
#   1. convert it to HF with miles' tools/convert_fsdp_to_hf.py into <run>/iter_XXXXXXX/hf
#   2. serve it with SGLang and run MRPD's scripts/eval/math.sh on the six math sets
#   3. results -> <run>/eval/iter_XXXXXXX/hf/<dataset>/summary.json (already-evaluated steps are skipped)
#   4. delete the HF copy unless KEEP_HF=1 (the FSDP checkpoint stays)
# Megatron runs: the torch_dist checkpoint of each exported step, converted to BF16 HF (see below); same
# result layout, labelled iter_<rollout id + 1>, i.e. by rollout steps (= optimizer steps for k = 1; a
# -spr<k> run has made k times as many optimizer steps), so runs line up on rollout/step.
#
# Every model is served the same way, whatever it was trained with: BF16 weights, BF16 KV cache, SGLang's
# default attention backend. FP8 (and -kv8) arms are therefore evaluated as the BF16 policies they trained.
#
# Stopping and resuming. Stop with Ctrl-C (SIGINT to the whole foreground group, e.g. in tmux), or let a
# reboot kill everything, then rerun the same command:
#   - a step counts as done only when all six summary.json exist and none has a timeout rate above
#     MAX_TIMEOUT_RATE (default 0.05), so a dataset whose server died under it is rerun;
#   - MRPD's eval.py runs with --resume: prompts already in results.jsonl are kept, prompts that were
#     in flight are rerun whole, timed-out samples are retried;
#   - conversions go to hf.tmp and are renamed to hf with a .complete marker only when they finished,
#     so a half-written HF copy is never served;
#   - it refuses to start while an SGLang server already answers on PORT or another eval.py runs (left
#     over from an interrupted eval, e.g. after `kill <pid>` of this script alone: that orphans eval.py).
# Do not evaluate the same run from two nodes at once.
#
# Optional: EVAL_STEPS="100 200 300" evaluates only those steps (empty: every checkpoint).
# Optional: EVAL_HOURS="10 15 20" adds, per run, the last checkpoint saved within each budget of run time
# (wall-clock from the checkpoints' save times, as in collect_wallclock.py; a run that finished earlier
# contributes its final checkpoint). With either set, only the listed checkpoints are evaluated.
#
# Run it in a separate container on GPUs that no training run uses, so eval never enters any run's
# wall-clock. Needs: the miles image (the grader's extra packages are installed below if missing), network access to
# the HF hub (datasets baohao/<name>), and all 8 GPUs of the node (MRPD defaults to SGLang dp=8).
set -euo pipefail

RUN_DIR=$(cd "${1:?usage: eval_checkpoints.sh <run_dir>}" && pwd)
MRPD_ROOT=${MRPD_ROOT:?"set MRPD_ROOT to a checkout of github.com/Yueeeeeeee/MRPD"}
MILES_ROOT=${MILES_ROOT:-/root/miles}
ORIGIN_HF_DIR=${ORIGIN_HF_DIR:-/work/ckpt/Math_Qwen3-4B-Instruct-2507_SFT}
KEEP_HF=${KEEP_HF:-0}
PYTHON=${PYTHON:-python}   # the image's Python (torch, safetensors, miles) for the converters
MAX_TIMEOUT_RATE=${MAX_TIMEOUT_RATE:-0.05}
EVAL_STEPS=${EVAL_STEPS:-}
EVAL_HOURS=${EVAL_HOURS:-}
export PORT=${PORT:-30000}   # MRPD's math.sh serves on this port
# Throughput: MRPD's math.sh serves TP 1 x DP 8 (a 4B model fits one GPU; TP would only add all-reduces).
# Its eval.py keeps MAX_CONCURRENT samples in flight in total (MRPD default 128 = 16 per GPU, which leaves
# decode latency-bound). 384 = 48 per GPU: at ~5k in-flight tokens per sample that is ~250k KV tokens of
# the ~350k a GPU holds at mem 0.8, so little retraction. Each sample's 1200 s timeout starts when it gets
# a slot, so more concurrency does not eat into it by queueing. Tool calls get as many sandbox slots, or a
# sample would wait for one inside its timeout. MAX_RUNNING_REQUESTS (128) is per DP replica (per GPU)
# and does not bind. Concurrency changes speed only, not what is scored.
export MAX_CONCURRENT=${MAX_CONCURRENT:-384}
export TOOL_SANDBOX_CONCURRENCY=${TOOL_SANDBOX_CONCURRENCY:-${MAX_CONCURRENT}}
# MRPD's eval sandbox inherits this environment. Without it, OpenBLAS reserves per-core buffers at
# import and the child's 4 GB RLIMIT_AS turns every later allocation (any sympy call) into MemoryError
# on many-core nodes. Same setting as the training sandbox (retool_miles/sandbox.py).
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export DATASETS=${DATASETS:-"aime24 aime25 amc23 minerva_math olympiadbench math500"}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

shopt -s nullglob

if [ -n "${EVAL_HOURS}" ]; then
    at_hours=$(python3 "${HERE}/collect_wallclock.py" "${RUN_DIR}" --steps-at-hours ${EVAL_HOURS})
    echo "EVAL_HOURS=${EVAL_HOURS} -> step(s) ${at_hours:-none yet}"
    EVAL_STEPS="${EVAL_STEPS} ${at_hours}"
fi

# Leftovers of an interrupted eval would make the new server fail on the port, or race the new eval.py
# on the same results.jsonl.
if curl -sf --noproxy '*' -m 5 "http://127.0.0.1:${PORT}/health" > /dev/null 2>&1; then
    echo "Something already serves port ${PORT}, most likely the SGLang server of an interrupted eval." >&2
    echo "Stop it first (pkill -f 'sglang.launch_server.*--port ${PORT}'), or set PORT." >&2
    exit 1
fi
if command -v pgrep > /dev/null && pgrep -f "eval/math/eval.py" > /dev/null; then
    echo "An eval.py is still running (pgrep -af eval/math/eval.py). Stop it first; two evals of one" >&2
    echo "checkpoint would write the same results.jsonl." >&2
    exit 1
fi

# MRPD's grader (eval/math/oat_math_grader.py, run by math.sh with `python`) imports these; the miles image
# lacks them. Installed here so a fresh container needs no manual step. EVAL_DEP_CHECK=0 skips this.
if [ "${EVAL_DEP_CHECK:-1}" = 1 ] && ! python -c "import math_verify, latex2sympy2_extended, pylatexenc" 2> /dev/null; then
    echo "installing MRPD's grader dependencies (math-verify, latex2sympy2_extended, pylatexenc)"
    python -m pip install -q math-verify latex2sympy2_extended pylatexenc
    python -c "import math_verify, latex2sympy2_extended, pylatexenc"
fi

# $1 = step label iter_XXXXXXX. Done = every dataset has a summary.json with an acceptable timeout rate.
# Results: <run>/eval/<label>/hf/<dataset>/summary.json; MRPD names the output after the served
# directory's basename, which is "hf" for both layouts below.
already_done() {
    python3 - "${RUN_DIR}/eval/$1/hf" "${MAX_TIMEOUT_RATE}" ${DATASETS} <<'PYEOF'
import json, sys
out, cap, datasets = sys.argv[1], float(sys.argv[2]), sys.argv[3:]
for ds in datasets:
    try:
        with open(f"{out}/{ds}/summary.json") as f:
            summary = json.load(f)
    except (OSError, ValueError):
        sys.exit(1)
    rate = (summary.get("timeout_stats") or {}).get("timeout_rate", 0.0)
    if rate > cap:
        print(f"  {ds}: timeout rate {rate:.1%} > {cap:.0%}, evaluating again (--resume retries only the timed-out samples)")
        sys.exit(1)
PYEOF
}

wanted() {
    [ -z "${EVAL_STEPS}${EVAL_HOURS}" ] && return 0
    local step=$((10#${1#iter_}))
    for s in ${EVAL_STEPS}; do
        [ "${step}" -eq "${s}" ] && return 0
    done
    return 1
}

run_math() {   # $1 = label, $2 = HF directory to serve
    EVAL_OUTPUT_ROOT="${RUN_DIR}/eval/$1" RESUME=1 bash "${MRPD_ROOT}/scripts/eval/math.sh" "$2"
}

# FSDP runs: <run>/iter_XXXXXXX/{model,meta.json} -> convert to <run>/iter_XXXXXXX/hf, evaluate, clean up.
for meta in "${RUN_DIR}"/iter_*/meta.json; do
    ckpt=$(dirname "${meta}")
    label=$(basename "${ckpt}")
    wanted "${label}" || continue
    if already_done "${label}"; then echo "skip ${label}: already evaluated"; continue; fi
    echo "=== ${label} (fsdp)"
    if [ ! -f "${ckpt}/hf/.complete" ]; then
        # HF's save_pretrained writes config.json before the weights, so a killed conversion leaves an
        # hf/ that looks finished. Convert aside and publish it only when complete.
        rm -rf "${ckpt}/hf" "${ckpt}/hf.tmp"
        "${PYTHON}" "${MILES_ROOT}/tools/convert_fsdp_to_hf.py" \
            --input-dir "${ckpt}" --output-dir "${ckpt}/hf.tmp" --origin-hf-dir "${ORIGIN_HF_DIR}"
        touch "${ckpt}/hf.tmp/.complete"
        mv "${ckpt}/hf.tmp" "${ckpt}/hf"
    fi
    python3 "${HERE}/check_hf_export.py" "${ckpt}/hf" "${ORIGIN_HF_DIR}"
    run_math "${label}" "${ckpt}/hf"
    if [ "${KEEP_HF}" != 1 ]; then rm -rf "${ckpt}/hf"; fi
done

# Megatron runs. Steps come from the --save-hf exports <run>/hf/rollout_RRRRRRR/.complete (rollout id R,
# labelled iter_<R + 1>). The weights come from the torch_dist checkpoint saved at the same step,
# <run>/iter_<R> (miles names Megatron checkpoints by rollout id, whatever --steps-per-rollout is; e.g.
# iter_0000299 is step 300, while FSDP names the same step iter_0000300; files __*_0.distcp, .metadata,
# metadata.json): the trainer's BF16 weights, so every arm is evaluated as the BF16 policy it trained.
# scripts/convert_megatron_to_hf.py converts them (miles' convert_torch_dist_to_hf.py needs a common.pt
# that miles' saves do not have) and checks the result against the export of the same step: equal where
# the export is BF16, within FP8 rounding where it is FP8.
# The --save-hf export itself is not usable for FP8-rollout runs: Megatron-Bridge is built from the FP8
# copy there and writes block-wise FP8 weights with *_scale_inv (and the FP8 config). Only when a step has
# no torch_dist checkpoint is the export served, and only if check_hf_export.py finds it plain BF16 (a
# BF16-rollout run), with the BF16 SFT config.
for done_marker in "${RUN_DIR}"/hf/rollout_*/.complete; do
    hf=$(dirname "${done_marker}")
    rid=$((10#$(basename "${hf}" | sed 's/^rollout_//')))
    label=$(printf "iter_%07d" $((rid + 1)))
    wanted "${label}" || continue
    if already_done "${label}"; then echo "skip ${label}: already evaluated"; continue; fi
    torch_dist=$(printf "%s/iter_%07d" "${RUN_DIR}" "${rid}")
    serve="${RUN_DIR}/eval_hf/${label}/hf"   # basename must be "hf" (MRPD names the results after it)
    if [ -f "${torch_dist}/.metadata" ]; then
        echo "=== ${label} (megatron, ${torch_dist})"
        if [ ! -f "${serve}/.complete" ]; then
            rm -rf "${RUN_DIR}/eval_hf/${label}"
            mkdir -p "${RUN_DIR}/eval_hf/${label}"
            "${PYTHON}" "${HERE}/convert_megatron_to_hf.py" --input-dir "${torch_dist}" \
                --output-dir "${serve}.tmp" --origin-hf-dir "${ORIGIN_HF_DIR}" --compare-export "${hf}"
            touch "${serve}.tmp/.complete"
            mv "${serve}.tmp" "${serve}"
        fi
        python3 "${HERE}/check_hf_export.py" "${serve}" "${ORIGIN_HF_DIR}"
    else
        echo "=== ${label} (megatron, no ${torch_dist}; trying the HF export ${hf})"
        if ! python3 "${HERE}/check_hf_export.py" "${hf}" "${ORIGIN_HF_DIR}"; then
            echo "${label}: no torch_dist checkpoint at ${torch_dist}, and the HF export is not plain BF16" >&2
            echo "(FP8-rollout runs export FP8). Cannot evaluate this step as the BF16 policy." >&2
            exit 1
        fi
        rm -rf "${RUN_DIR}/eval_hf/${label}"
        mkdir -p "${serve}"
        ln -sf "${hf}"/*.safetensors "${serve}/"
        [ -f "${hf}/model.safetensors.index.json" ] && ln -sf "${hf}/model.safetensors.index.json" "${serve}/"
        for f in "${ORIGIN_HF_DIR}"/*.json "${ORIGIN_HF_DIR}"/merges.txt; do
            case "$(basename "$f")" in model.safetensors.index.json) continue;; esac
            cp "$f" "${serve}/"
        done
    fi
    run_math "${label}" "${serve}"
    if [ "${KEEP_HF}" != 1 ]; then rm -rf "${RUN_DIR}/eval_hf/${label}"; fi
done
