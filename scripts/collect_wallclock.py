#!/usr/bin/env python3
"""Join offline eval results with each checkpoint's wall-clock time, across runs.

    python scripts/collect_wallclock.py /root/runs/onpolicyness/*  --csv results.csv --plot results.png

Wall-clock of checkpoint iter_N = the save timestamp in iter_N/meta.json minus the run's launch time
(run_meta.json, written by run_retool.py). That counts startup, every rollout and training step, and
the checkpoint saves themselves; it excludes offline eval. Runs that were restarted have more than one
launch: their downtime between launches is removed by measuring each checkpoint from the most recent
launch before it and adding the full length of the earlier segments (taken as each segment's last
export).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path

ITER_RE = re.compile(r"iter_(\d+)$")
# eval_checkpoints.sh's DATASETS; a checkpoint counts only once all of them are scored
EXPECTED_DATASETS = set(os.environ.get("DATASETS", "aime24 aime25 amc23 minerva_math olympiadbench math500").split())


def _launch_times(run: Path) -> list[float]:
    meta = run / "run_meta.json"
    if not meta.exists():
        return []
    return sorted(launch["launch_time"] for launch in json.loads(meta.read_text())["launches"])


ROLLOUT_RE = re.compile(r"rollout_(\d+)$")


def _checkpoints(run: Path) -> list[tuple[int, float, Path]]:
    """(optimizer steps done, save timestamp, label) of every finished checkpoint.

    FSDP: miles writes iter_N/meta.json last, with the wall-clock time of the save (N = steps done).
    Megatron: --save-hf writes hf/rollout_R and then its .complete marker (R + 1 rollout steps done,
    = optimizer steps for k = 1; a -spr<k> run has made k times as many optimizer steps).
    The label is <run>/iter_<steps>, the name eval_checkpoints.sh files results under for both.
    """
    out = []
    for meta in run.glob("iter_*/meta.json"):
        match = ITER_RE.search(meta.parent.name)
        if not match:  # Megatron torch_dist dirs have metadata.json, not meta.json; their steps come from hf/
            continue
        timestamp = json.loads(meta.read_text()).get("timestamp") or meta.stat().st_mtime
        out.append((int(match.group(1)), float(timestamp), meta.parent))
    for marker in run.glob("hf/rollout_*/.complete"):
        match = ROLLOUT_RE.search(marker.parent.name)
        if match:
            steps = int(match.group(1)) + 1
            out.append((steps, marker.stat().st_mtime, run / f"iter_{steps:07d}"))
    return sorted(out)


def _wallclock(checkpoints: list[tuple[int, float, Path]], launches: list[float]) -> dict[int, float]:
    """Seconds of active run time at each checkpoint, stitching restarted segments together."""
    result: dict[int, float] = {}
    offset = 0.0
    for i, start in enumerate(launches):
        end = launches[i + 1] if i + 1 < len(launches) else float("inf")
        segment = [(step, t) for step, t, _ in checkpoints if start <= t < end]
        for step, t in segment:
            result[step] = offset + (t - start)
        if segment:
            offset += segment[-1][1] - start
    return result


def _scores(iter_dir: Path, run: Path) -> tuple[dict[str, float], float]:
    """Per-dataset accuracy and the worst timeout rate.

    MRPD's eval drops timed-out samples (1200 s wall-clock cap) from the accuracy instead of counting
    them wrong, so a policy that times out more is not penalized. Keep an eye on that rate.
    """
    scores, worst_timeout = {}, 0.0
    for summary in (run / "eval" / iter_dir.name).glob("*/*/summary.json"):
        data = json.loads(summary.read_text())
        scores[summary.parent.name] = data["accuracy"]
        worst_timeout = max(worst_timeout, data.get("timeout_stats", {}).get("timeout_rate", 0.0))
    return scores, worst_timeout


def _timeout_rates(iter_dir: Path, run: Path) -> dict[str, float]:
    rates = {}
    for summary in (run / "eval" / iter_dir.name).glob("*/*/summary.json"):
        rates[summary.parent.name] = json.loads(summary.read_text()).get("timeout_stats", {}).get("timeout_rate", 0.0)
    return rates


def _exp_meta(run: Path) -> dict:
    meta = run / "run_meta.json"
    return json.loads(meta.read_text())["script_args"] if meta.exists() else {}


def steps_at_hours(run: Path, hours: list[float]) -> list[int]:
    """For each budget H, the last checkpoint saved within H hours of run time (what the run would hand
    over if stopped at H). Left out while the run is still short of H and not finished, since a later
    checkpoint may still come before H."""
    launches = _launch_times(run)
    if not launches:
        return []
    wall = _wallclock(_checkpoints(run), launches)
    if not wall:
        return []
    final = max(wall) >= (_exp_meta(run).get("num_rollout") or 300)
    picked = set()
    for h in hours:
        within = [step for step, sec in wall.items() if sec <= h * 3600]
        if within and (final or max(wall.values()) > h * 3600):
            picked.add(max(within))
    return sorted(picked)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--plot", type=Path)
    parser.add_argument("--json", type=Path, help="all rows (every column plus per-dataset timeout rates) as a JSON list")
    parser.add_argument(
        "--steps-at-hours", type=float, nargs="+", metavar="H",
        help="print, per run, the checkpoint steps at these wall-clock budgets (eval_checkpoints.sh EVAL_HOURS) and exit",
    )
    args = parser.parse_args()

    if args.steps_at_hours:
        for run in args.runs:
            print(" ".join(map(str, steps_at_hours(run, args.steps_at_hours))))
        return

    rows = []
    datasets: set[str] = set()
    for run in args.runs:
        if not run.is_dir():
            continue
        launches = _launch_times(run)
        if not launches:
            print(f"[skip] {run}: no run_meta.json", file=sys.stderr)
            continue
        if len(launches) > 1:
            print(f"[note] {run}: {len(launches)} launches, downtime between them removed", file=sys.stderr)
        checkpoints = _checkpoints(run)
        wall = _wallclock(checkpoints, launches)
        meta = _exp_meta(run)
        for step, _, iter_dir in checkpoints:
            scores, timeout_rate = _scores(iter_dir, run)
            if not scores:
                continue
            if set(scores) != EXPECTED_DATASETS:
                # an interrupted eval: a mean over fewer sets is not comparable with the six-set mean
                print(f"[skip] {run.name} {iter_dir.name}: only {sorted(scores)} evaluated", file=sys.stderr)
                continue
            if timeout_rate > 0.01:
                print(f"[warn] {run.name} {iter_dir.name}: eval timeout rate {timeout_rate:.1%}", file=sys.stderr)
            datasets |= scores.keys()
            rows.append(
                {
                    "run": run.name,
                    "level": meta.get("level", ""),
                    "staleness": meta.get("staleness", "") if meta.get("level") == "fully-async" else "",
                    "correction": meta.get("correction", ""),
                    "backend": meta.get("backend", "fsdp"),
                    "rollout_precision": meta.get("rollout_precision", "bf16"),
                    "kv_cache_dtype": meta.get("kv_cache_dtype", "auto"),
                    "steps_per_rollout": meta.get("steps_per_rollout", 1),
                    "actor_gpus": meta.get("actor_gpus", "") if meta.get("level") != "strict" else "",
                    "step": step,
                    "hours": round(wall.get(step, float("nan")) / 3600, 4),
                    **scores,
                    "mean": sum(scores.values()) / len(scores),
                    "max_timeout_rate": timeout_rate,
                    "_iter_dir": str(iter_dir),
                    "_run_dir": str(run),
                }
            )

    if not rows:
        sys.exit("no evaluated checkpoints found")
    columns = ["run", "level", "staleness", "correction", "backend", "rollout_precision", "kv_cache_dtype", "steps_per_rollout", "actor_gpus", "step", "hours", *sorted(datasets), "mean", "max_timeout_rate"]
    rows.sort(key=lambda r: (r["run"], r["step"]))

    width = max(len(r["run"]) for r in rows)
    print(f"{'run':<{width}}  {'step':>5}  {'hours':>6}  {'mean':>6}")
    for r in rows:
        print(f"{r['run']:<{width}}  {r['step']:>5}  {r['hours']:>6.2f}  {r['mean']:>6.3f}")

    if args.json:
        for r in rows:
            iter_dir = Path(r.pop("_iter_dir"))
            r["timeout_rate"] = _timeout_rates(iter_dir, Path(r.pop("_run_dir")))
        args.json.write_text(json.dumps(rows, indent=1) + "\n")
    if args.csv:
        with args.csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    if args.plot:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        for run in sorted({r["run"] for r in rows}):
            pts = [r for r in rows if r["run"] == run]
            axes[0].plot([p["hours"] for p in pts], [p["mean"] for p in pts], marker="o", label=run)
            axes[1].plot([p["step"] for p in pts], [p["mean"] for p in pts], marker="o", label=run)
        axes[0].set_xlabel("wall-clock (h, 8x H100)")
        axes[1].set_xlabel("rollout step")
        axes[0].set_ylabel("mean accuracy, 6 math sets")
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(args.plot, dpi=150)


if __name__ == "__main__":
    main()
