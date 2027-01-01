#!/bin/bash
# One command for the whole study: evaluate every finished checkpoint of every run, then build the
# accuracy-vs-hours table.
#
#   MRPD_ROOT=/work/MRPD bash /work/on-policyness/scripts/eval_all.sh            # all runs, all steps
#   EVAL_STEPS="100 200 300" MRPD_ROOT=/work/MRPD bash .../eval_all.sh             # a cheaper first pass
#   EVAL_HOURS="10 15 20" MRPD_ROOT=/work/MRPD bash .../eval_all.sh                # each run's checkpoint at 10/15/20 h
#   MRPD_ROOT=/work/MRPD bash .../eval_all.sh /work/runs/onpolicyness/mg-fa4*      # only some runs
#
# Arguments: run directories, or one directory holding them (default /work/runs/onpolicyness).
# Stop with Ctrl-C and rerun the same command to continue; see eval_checkpoints.sh for why that is
# safe. Per-run logs: <root>/_eval_logs/<run>.log. Results: <root>/eval_results.{csv,json,png}; to rebuild
# them without evaluating: python scripts/collect_wallclock.py <root>/*/ --json ... --csv ...
# Runs still training are fine: only finished checkpoints are evaluated, the rest on the next rerun.
set -uo pipefail
trap 'echo "interrupted; rerun the same command to continue" >&2; exit 130' INT TERM

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
: "${MRPD_ROOT:?set MRPD_ROOT to a checkout of github.com/Yueeeeeeee/MRPD}"
# MRPD prints every assistant turn of every trace by default; that is GBs of log per checkpoint and
# changes nothing in results.jsonl / summary.json.
export PRINT_TURNS=${PRINT_TURNS:-0} DEBUG_TRACE=${DEBUG_TRACE:-0}

if [ $# -eq 1 ] && [ ! -f "$1/run_meta.json" ]; then
    ROOT=$(cd "$1" && pwd); RUNS=("${ROOT}"/*/)
elif [ $# -ge 1 ]; then
    RUNS=("$@"); ROOT=$(cd "$(dirname "${RUNS[0]%/}")" && pwd)
else
    ROOT=/work/runs/onpolicyness; RUNS=("${ROOT}"/*/)
fi
LOG_DIR=${LOG_DIR:-${ROOT}/_eval_logs}
mkdir -p "${LOG_DIR}"

failed=()
for run in "${RUNS[@]}"; do
    run=${run%/}
    [ -f "${run}/run_meta.json" ] || continue   # not a run directory (e.g. _eval_logs)
    name=$(basename "${run}")
    echo "##### ${name}  (log: ${LOG_DIR}/${name}.log)"
    if ! bash "${HERE}/eval_checkpoints.sh" "${run}" >> "${LOG_DIR}/${name}.log" 2>&1; then
        failed+=("${name}")
        echo "  FAILED, see the end of ${LOG_DIR}/${name}.log" >&2
        # A leftover server or eval.py stops every later run the same way; no point going on.
        if tail -n 5 "${LOG_DIR}/${name}.log" | grep -q -e "already serves port" -e "eval.py is still running"; then
            break
        fi
    fi
    last=$(grep -E "^(skip|===) " "${LOG_DIR}/${name}.log" | tail -n 1)
    echo "  last: ${last:-no finished checkpoint to evaluate${EVAL_STEPS:+ at step(s) ${EVAL_STEPS}}${EVAL_HOURS:+ at ${EVAL_HOURS} h}}"
done

python3 "${HERE}/collect_wallclock.py" "${RUNS[@]}" \
    --csv "${ROOT}/eval_results.csv" --json "${ROOT}/eval_results.json" --plot "${ROOT}/eval_results.png" || true
if [ ${#failed[@]} -gt 0 ]; then
    echo "failed runs: ${failed[*]}" >&2
    exit 1
fi
