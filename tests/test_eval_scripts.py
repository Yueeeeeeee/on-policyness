"""eval_checkpoints.sh / check_hf_export.py with a fake MRPD and a fake converter: interrupt and resume.

No GPU, SGLang or MRPD needed. The fake math.sh writes a summary.json per dataset the way MRPD does
(<EVAL_OUTPUT_ROOT>/<basename of served dir>/<dataset>/summary.json) and logs what it served.
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "eval_checkpoints.sh"
CHECK = REPO / "scripts" / "check_hf_export.py"
DATASETS = "aime24 math500"

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")

FAKE_MATH_SH = r"""#!/bin/bash
set -euo pipefail
served="$1"
[ -f "${served}/config.json" ] || { echo "fake math.sh: no config.json in ${served}" >&2; exit 1; }
echo "${served} RESUME=${RESUME:-}" >> "${FAKE_LOG}"
echo "MAX_CONCURRENT=${MAX_CONCURRENT:-} TOOL_SANDBOX_CONCURRENCY=${TOOL_SANDBOX_CONCURRENCY:-}" > "${FAKE_LOG}.env"
for ds in ${DATASETS}; do
    out="${EVAL_OUTPUT_ROOT}/$(basename "${served}")/${ds}"
    mkdir -p "${out}"
    printf '{"accuracy": 0.5, "timeout_stats": {"timeout_rate": %s}}\n' "${FAKE_TIMEOUT:-0.0}" > "${out}/summary.json"
done
"""

FAKE_CONVERTER = r"""import argparse, os, sys
p = argparse.ArgumentParser()
p.add_argument("--input-dir"); p.add_argument("--output-dir"); p.add_argument("--origin-hf-dir")
a = p.parse_args()
if os.path.exists(a.output_dir):
    sys.exit("output dir exists")  # the real converter refuses without --force
os.makedirs(a.output_dir)
open(os.path.join(a.output_dir, "config.json"), "w").write("{}")  # HF writes config.json first
if os.environ.get("FAKE_CONVERT_DIE"):
    sys.exit(1)  # killed before the weights
import shutil
shutil.copy(os.path.join(a.origin_hf_dir, "model.safetensors"), os.path.join(a.output_dir, "model.safetensors"))
"""




def _safetensors(path: Path, tensors: dict[str, tuple[str, list[int]]]) -> None:
    sizes = {"BF16": 2, "F32": 4, "F8_E4M3": 1}
    header, offset = {}, 0
    for name, (dtype, shape) in tensors.items():
        n = sizes[dtype]
        for d in shape:
            n *= d
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + n]}
        offset += n
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * offset)


BF16_MODEL = {"model.embed_tokens.weight": ("BF16", [8, 4]), "model.layers.0.mlp.down_proj.weight": ("BF16", [4, 4])}


@pytest.fixture
def env(tmp_path):
    mrpd = tmp_path / "MRPD" / "scripts" / "eval"
    mrpd.mkdir(parents=True)
    (mrpd / "math.sh").write_text(FAKE_MATH_SH)
    miles = tmp_path / "miles" / "tools"
    miles.mkdir(parents=True)
    (miles / "convert_fsdp_to_hf.py").write_text(FAKE_CONVERTER)
    origin = tmp_path / "sft"
    origin.mkdir()
    (origin / "config.json").write_text('{"torch_dtype": "bfloat16", "vocab_size": 151936}')
    (origin / "merges.txt").write_text("")
    _safetensors(origin / "model.safetensors", BF16_MODEL)
    e = dict(os.environ)
    e.update(
        MRPD_ROOT=str(tmp_path / "MRPD"),
        MILES_ROOT=str(tmp_path / "miles"),
        ORIGIN_HF_DIR=str(origin),
        DATASETS=DATASETS,
        FAKE_LOG=str(tmp_path / "served.log"),
        PORT="39917",
        PYTHON=sys.executable,
        EVAL_DEP_CHECK="0",
    )
    return tmp_path, e


def _run(run_dir: Path, e: dict, **extra) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(SCRIPT), str(run_dir)], env={**e, **extra}, capture_output=True, text=True)


def _served(tmp: Path) -> list[str]:
    log = tmp / "served.log"
    return log.read_text().splitlines() if log.exists() else []


def _fsdp_run(tmp: Path, steps=(20, 40)) -> Path:
    run = tmp / "runs" / "sync_tis_s1234"
    for s in steps:
        ckpt = run / f"iter_{s:07d}"
        ckpt.mkdir(parents=True)
        (ckpt / "meta.json").write_text("{}")
    return run


def test_fsdp_killed_conversion_is_redone_not_served(env):
    tmp, e = env
    run = _fsdp_run(tmp, steps=(20,))
    r = _run(run, e, FAKE_CONVERT_DIE="1")
    assert r.returncode != 0 and _served(tmp) == []
    assert (run / "iter_0000020" / "hf.tmp" / "config.json").exists()  # what a killed conversion leaves
    r = _run(run, e)
    assert r.returncode == 0, r.stderr
    assert _served(tmp) == [f"{run}/iter_0000020/hf RESUME=1"]
    assert (run / "eval" / "iter_0000020" / "hf" / "math500" / "summary.json").exists()
    assert not (run / "iter_0000020" / "hf").exists() and not (run / "iter_0000020" / "hf.tmp").exists()


def test_old_hf_dir_without_marker_is_reconverted(env):
    tmp, e = env
    run = _fsdp_run(tmp, steps=(20,))
    stale = run / "iter_0000020" / "hf"
    stale.mkdir()
    (stale / "config.json").write_text("{}")  # config.json but no weights: the old script served this
    assert _run(run, e).returncode == 0
    assert _served(tmp) == [f"{stale} RESUME=1"]


def test_done_steps_skipped_and_high_timeout_rerun(env):
    tmp, e = env
    run = _fsdp_run(tmp)
    assert _run(run, e).returncode == 0 and len(_served(tmp)) == 2
    r = _run(run, e)
    assert r.returncode == 0 and len(_served(tmp)) == 2 and r.stdout.count("already evaluated") == 2
    # a dataset whose server died under it: summary.json exists but most samples "timed out"
    summary = run / "eval" / "iter_0000040" / "hf" / "aime24" / "summary.json"
    summary.write_text('{"accuracy": 0.9, "timeout_stats": {"timeout_rate": 0.6}}')
    r = _run(run, e)
    assert r.returncode == 0 and _served(tmp)[-1] == f"{run}/iter_0000040/hf RESUME=1" and len(_served(tmp)) == 3
    # a missing dataset (interrupted between datasets) is redone too
    (run / "eval" / "iter_0000020" / "hf" / "math500" / "summary.json").unlink()
    assert _run(run, e).returncode == 0 and _served(tmp)[-1].startswith(f"{run}/iter_0000020/hf")


def test_eval_steps_filter(env):
    tmp, e = env
    run = _fsdp_run(tmp, steps=(20, 40, 60))
    assert _run(run, e, EVAL_STEPS="40").returncode == 0
    assert _served(tmp) == [f"{run}/iter_0000040/hf RESUME=1"]


def _timed_fsdp_run(tmp: Path, hours: dict, num_rollout: int) -> Path:
    run = tmp / "runs" / "sync_tis_s1234"
    run.mkdir(parents=True)
    t0 = 1_000_000.0
    (run / "run_meta.json").write_text(json.dumps({"script_args": {"num_rollout": num_rollout}, "launches": [{"launch_time": t0}]}))
    for s, h in hours.items():
        ckpt = run / f"iter_{s:07d}"
        ckpt.mkdir()
        (ckpt / "meta.json").write_text(json.dumps({"timestamp": t0 + h * 3600}))
    return run


def test_eval_hours_picks_the_checkpoint_each_budget_would_hand_over(env):
    tmp, e = env
    run = _timed_fsdp_run(tmp, {20: 5, 40: 9, 60: 11, 80: 16}, num_rollout=80)
    r = _run(run, e, EVAL_HOURS="10 15 20")
    assert r.returncode == 0, r.stderr
    # 10 h -> 40 (saved at 9 h), 15 h -> 60, 20 h -> 80: finished at 16 h, so that is what it hands over
    assert _served(tmp) == [f"{run}/iter_{s:07d}/hf RESUME=1" for s in (40, 60, 80)]


def test_eval_hours_waits_while_a_run_is_short_of_the_budget(env):
    tmp, e = env
    run = _timed_fsdp_run(tmp, {20: 5, 40: 9, 60: 11, 80: 16}, num_rollout=300)
    assert _run(run, e, EVAL_HOURS="10 20").returncode == 0
    assert _served(tmp) == [f"{run}/iter_0000040/hf RESUME=1"]  # 20 h: still training at 16 h, not yet known
    assert _run(run, e, EVAL_HOURS="30", EVAL_STEPS="20").returncode == 0
    assert _served(tmp)[-1] == f"{run}/iter_0000020/hf RESUME=1" and len(_served(tmp)) == 2


def _megatron_run(tmp: Path, tensors: dict, rid: int = 299, name: str = "mg-fa4-a2-fp8-kv8_tis_s1234") -> Path:
    run = tmp / "runs" / name
    hf = run / "hf" / f"rollout_{rid:07d}"
    hf.mkdir(parents=True)
    _safetensors(hf / "model.safetensors", tensors)
    (hf / "config.json").write_text('{"quantization_config": {"quant_method": "fp8"}}')  # copied from the FP8 copy
    (hf / ".complete").write_text("")
    return run


def test_megatron_bf16_export_served_with_bf16_config(env):
    tmp, e = env
    run = _megatron_run(tmp, BF16_MODEL)
    r = _run(run, e)
    assert r.returncode == 0, r.stderr
    assert "ok: plain BF16 export" in r.stdout
    assert _served(tmp) == [f"{run}/eval_hf/iter_0000300/hf RESUME=1"]
    assert (run / "eval" / "iter_0000300" / "hf" / "aime24" / "summary.json").exists()
    assert not (run / "eval_hf" / "iter_0000300").exists()


@pytest.mark.parametrize(
    "tensors",
    [
        {**BF16_MODEL, "model.layers.0.mlp.down_proj.weight": ("F8_E4M3", [4, 4])},
        {**BF16_MODEL, "model.layers.0.mlp.down_proj.weight_scale_inv": ("F32", [1, 1])},
        {"model.embed_tokens.weight": ("BF16", [8, 4])},  # a tensor missing
    ],
    ids=["fp8-tensor", "scale-companion", "missing-tensor"],
)
def test_megatron_non_bf16_export_refused(env, tensors):
    tmp, e = env
    run = _megatron_run(tmp, tensors)
    r = _run(run, e)
    assert r.returncode != 0 and _served(tmp) == []
    assert "not a plain BF16 export" in r.stderr


def test_tied_lm_head_is_not_a_difference(env, tmp_path):
    tmp, _ = env
    export = tmp_path / "export"
    export.mkdir()
    _safetensors(export / "model.safetensors", {**BF16_MODEL, "lm_head.weight": ("BF16", [8, 4])})
    r = subprocess.run(["python3", str(CHECK), str(export), str(tmp / "sft")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_collect_skips_partially_evaluated_steps(env, tmp_path):
    tmp, _ = env
    run = _fsdp_run(tmp, steps=(20, 40))
    (run / "run_meta.json").write_text(json.dumps({"script_args": {"level": "sync"}, "launches": [{"launch_time": 0}]}))
    for step, sets in ((20, ["aime24", "math500"]), (40, ["aime24"])):
        for ds in sets:
            d = run / "eval" / f"iter_{step:07d}" / "hf" / ds
            d.mkdir(parents=True)
            (d / "summary.json").write_text('{"accuracy": 0.5, "timeout_stats": {"timeout_rate": 0.0}}')
    out = tmp_path / "r.csv"
    js = tmp_path / "r.json"
    r = subprocess.run(
        ["python3", str(REPO / "scripts" / "collect_wallclock.py"), str(run), "--csv", str(out), "--json", str(js)],
        env={**os.environ, "DATASETS": DATASETS},
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
    assert "iter_0000040: only ['aime24'] evaluated" in r.stderr
    rows = out.read_text().splitlines()
    assert len(rows) == 2 and rows[1].split(",")[rows[0].split(",").index("step")] == "20"
    (row,) = json.loads(js.read_text())
    assert row["step"] == 20 and row["mean"] == 0.5 and row["level"] == "sync"
    assert row["timeout_rate"] == {"aime24": 0.0, "math500": 0.0} and "_iter_dir" not in row


def test_eval_all_one_command(env):
    tmp, e = env
    fsdp = _fsdp_run(tmp, steps=(20,))
    mg = _megatron_run(tmp, BF16_MODEL, rid=19)
    for run in (fsdp, mg):
        (run / "run_meta.json").write_text(json.dumps({"script_args": {"level": "sync"}, "launches": [{"launch_time": 0}]}))
    (tmp / "runs" / "not_a_run").mkdir()
    r = subprocess.run(["bash", str(REPO / "scripts" / "eval_all.sh"), str(tmp / "runs")], env=e, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    rows = json.loads((tmp / "runs" / "eval_results.json").read_text())
    assert sorted((x["run"], x["step"]) for x in rows) == [("mg-fa4-a2-fp8-kv8_tis_s1234", 20), ("sync_tis_s1234", 20)]
    assert (tmp / "runs" / "_eval_logs" / "sync_tis_s1234.log").exists()
    # rerun: nothing evaluated again
    n = len(_served(tmp))
    assert subprocess.run(["bash", str(REPO / "scripts" / "eval_all.sh"), str(tmp / "runs")], env=e).returncode == 0
    assert len(_served(tmp)) == n


def test_concurrency_defaults_and_override(env):
    tmp, e = env
    run = _fsdp_run(tmp, steps=(20, 40))
    assert _run(run, e, EVAL_STEPS="20").returncode == 0
    assert (tmp / "served.log.env").read_text().split() == ["MAX_CONCURRENT=384", "TOOL_SANDBOX_CONCURRENCY=384"]
    assert _run(run, e, EVAL_STEPS="40", MAX_CONCURRENT="128").returncode == 0
    assert (tmp / "served.log.env").read_text().split() == ["MAX_CONCURRENT=128", "TOOL_SANDBOX_CONCURRENCY=128"]


def _torch_dist_run(tmp: Path, e: dict, rid: int = 299, name: str = "mg-fa4-a2-fp8-kv8_tis_s1234", export=None, torch_dist=True):
    """A Megatron FP8-rollout run as miles leaves it: FP8 --save-hf export + torch_dist at iter_<rid>."""
    pytest.importorskip("torch")
    from megatron_fixture import CFG, fp8_export, hf_tensors, write_hf, write_torch_dist

    hf = hf_tensors()
    origin = write_hf(tmp / "sft_tiny", hf)
    (origin / "merges.txt").write_text("")
    run = tmp / "runs" / name
    exp = write_hf(run / "hf" / f"rollout_{rid:07d}", export(hf) if export else fp8_export(hf),
                   {**CFG, "quantization_config": {"quant_method": "fp8"}})
    (exp / ".complete").write_text("")
    if torch_dist:
        write_torch_dist(run / f"iter_{rid:07d}", hf)
    return run, {**e, "ORIGIN_HF_DIR": str(origin)}


def test_megatron_fp8_run_evaluates_the_torch_dist_bf16_weights(env):
    tmp, e = env
    run, e = _torch_dist_run(tmp, e)
    r = _run(run, e)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "FP8 tensors, dequantized" in r.stdout and "ok: plain BF16 export" in r.stdout
    assert _served(tmp) == [f"{run}/eval_hf/iter_0000300/hf RESUME=1"]
    assert (run / "eval" / "iter_0000300" / "hf" / "math500" / "summary.json").exists()
    assert not any((run / "eval_hf").iterdir())


def test_megatron_spr_checkpoint_is_still_named_by_rollout_id(env):
    tmp, e = env
    run, e = _torch_dist_run(tmp, e, rid=149, name="mg-fa4-a2-spr2-fp8_tis_s1234")
    assert _run(run, e).returncode == 0
    assert (run / "eval" / "iter_0000150" / "hf" / "aime24" / "summary.json").exists()


def test_megatron_mismatching_export_stops_before_serving(env):
    tmp, e = env
    from megatron_fixture import fp8_export

    def shifted(hf):
        hf = dict(hf)
        hf["model.layers.0.mlp.up_proj.weight"] = hf["model.layers.0.mlp.gate_proj.weight"]
        return fp8_export(hf)

    run, e = _torch_dist_run(tmp, e, export=shifted)
    r = _run(run, e)
    assert r.returncode != 0 and _served(tmp) == []
    assert "up_proj.weight: relative error" in r.stdout


def test_megatron_fp8_export_without_torch_dist_fails_clearly(env):
    tmp, e = env
    run, e = _torch_dist_run(tmp, e, torch_dist=False)
    r = _run(run, e)
    assert r.returncode != 0 and _served(tmp) == []
    assert "no torch_dist checkpoint" in r.stderr


def test_killed_torch_dist_conversion_is_redone(env):
    tmp, e = env
    run, e = _torch_dist_run(tmp, e)
    half = run / "eval_hf" / "iter_0000300" / "hf.tmp"
    half.mkdir(parents=True)
    (half / "config.json").write_text("{}")
    r = _run(run, e)
    assert r.returncode == 0, r.stdout + r.stderr
    assert _served(tmp) == [f"{run}/eval_hf/iter_0000300/hf RESUME=1"]


def test_megatron_step_grid_and_hours_use_rollout_id_plus_one(env):
    """Megatron saves rollout ids 19, 39, ..., 299 (torch_dist iter_<R>, export hf/rollout_<R>). Step s is
    R + 1 everywhere: EVAL_STEPS="100 ... 300" must pick R = 99 ... 299, label them iter_<R + 1>, and
    EVAL_HOURS must count the same way (the final checkpoint is step 300 = num_rollout)."""
    tmp, e = env
    pytest.importorskip("torch")
    from megatron_fixture import CFG, fp8_export, hf_tensors, write_hf, write_torch_dist

    hf = hf_tensors()
    origin = write_hf(tmp / "sft_tiny", hf)
    e = {**e, "ORIGIN_HF_DIR": str(origin)}
    run = tmp / "runs" / "mg-fa4-a2-spr2-fp8-kv8_tis_s1234"
    t0 = 1_000_000.0
    rids = list(range(59, 300, 20))  # 59 ... 299
    for i, rid in enumerate(rids):
        exp = write_hf(run / "hf" / f"rollout_{rid:07d}", fp8_export(hf), {**CFG, "quantization_config": {"quant_method": "fp8"}})
        (exp / ".complete").write_text("")
        t = t0 + (i + 1) * 3600  # step 60 at 1 h, 80 at 2 h, ..., 300 at 13 h
        os.utime(exp / ".complete", (t, t))
        write_torch_dist(run / f"iter_{rid:07d}", hf)
    (run / "run_meta.json").write_text(json.dumps({"script_args": {"num_rollout": 300}, "launches": [{"launch_time": t0}]}))

    r = _run(run, e, EVAL_STEPS=" ".join(map(str, range(100, 301, 20))))
    assert r.returncode == 0, r.stdout + r.stderr
    assert _served(tmp) == [f"{run}/eval_hf/iter_{s:07d}/hf RESUME=1" for s in range(100, 301, 20)]
    for s in range(100, 301, 20):
        assert f"=== iter_{s:07d} (megatron, {run}/iter_{s - 1:07d})" in r.stdout
    assert not (run / "eval" / "iter_0000080").exists()

    # 5.5 h -> step 140 (saved at 5 h); 20 h -> 300, the final checkpoint at 13 h
    out = subprocess.run(["python3", str(REPO / "scripts" / "collect_wallclock.py"), str(run), "--steps-at-hours", "5.5", "20"],
                         capture_output=True, text=True, check=True).stdout.split()
    assert out == ["140", "300"]
