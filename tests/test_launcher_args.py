"""Run names and the staleness / steps-per-rollout flags the launcher passes to miles.

Off the node (no miles or typer installed) the launcher is imported against small stand-ins, which is
enough to exercise ScriptArgs.__post_init__ and build_train_args.
"""

from __future__ import annotations

import importlib
import re
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _install_stubs() -> None:
    sys.modules.setdefault("typer", types.ModuleType("typer"))
    for name in ("miles", "miles.utils", "miles.utils.external_utils"):
        sys.modules.setdefault(name, types.ModuleType(name))
    top = types.ModuleType("miles.true_on_policy")
    top.build_true_on_policy_launch_plan = lambda *a, **k: (_ for _ in ()).throw(NotImplementedError)
    top.get_megatron_model_type = lambda name: "qwen3-4B"
    sys.modules["miles.true_on_policy"] = top

    cu = types.ModuleType("miles.utils.external_utils.command_utils")

    @dataclass
    class ExecuteTrainConfig:
        pass

    cu.ExecuteTrainConfig = ExecuteTrainConfig
    cu.create_run_id = lambda: "test"
    cu.dataclass_cli = lambda f: f
    cu.repo_base_dir = "/root/miles"
    sys.modules["miles.utils.external_utils.command_utils"] = cu
    sys.modules["miles.utils.external_utils"].command_utils = cu


@pytest.fixture(scope="module")
def R():
    try:
        import miles.utils.external_utils.command_utils  # noqa: F401
        import typer  # noqa: F401
    except ImportError:
        _install_stubs()
    sys.path.insert(0, str(SCRIPTS))
    try:
        return importlib.import_module("run_retool")
    finally:
        sys.path.remove(str(SCRIPTS))


def _flag(train_args: str, name: str):
    m = re.search(rf"--{name}(?: ([^-\s]\S*))?(?=\s|$)", train_args)
    return None if m is None else (m.group(1) or True)


def _build(R, **kw):
    args = R.ScriptArgs(**kw)
    train_args, _, _ = R.build_train_args(args)
    return args.exp_name, {
        f: _flag(train_args, f)
        for f in ("global-batch-size", "num-steps-per-rollout", "max-weight-staleness", "async-submit-within-staleness")
    }


@pytest.mark.parametrize(
    "kw,name,flags",
    [
        # k = 1: unchanged names and flags, so existing runs resume in place
        (dict(level="sync"), "sync_tis_s1234", ("512", None, None, None)),
        (dict(level="one-step"), "one-step-a2_tis_s1234", ("512", None, None, None)),
        (dict(level="fully-async", staleness=4), "fa4-a2_tis_s1234", ("512", None, "4", True)),
        (
            dict(level="fully-async", staleness=2, backend="megatron", rollout_precision="fp8"),
            "mg-fa2-a2-fp8_tis_s1234",
            ("512", None, "2", True),
        ),
        # k > 1: mini-batches of 512 / k, no submission gate
        (dict(level="sync", steps_per_rollout=4), "sync-spr4_tis_s1234", ("128", "4", None, None)),
        (dict(level="one-step", steps_per_rollout=2), "one-step-a2-spr2_tis_s1234", ("256", "2", None, None)),
        # FSDP versions count weight pushes: N passes through
        (dict(level="fully-async", staleness=4, steps_per_rollout=4), "fa4-a2-spr4_tis_s1234", ("128", "4", "4", None)),
        # Megatron versions count optimizer steps: N * k
        (
            dict(level="fully-async", staleness=2, steps_per_rollout=4, backend="megatron", rollout_precision="fp8"),
            "mg-fa2-a2-spr4-fp8_tis_s1234",
            ("128", "4", "8", None),
        ),
        # k = 1 control without the gate
        (dict(level="fully-async", staleness=4, submit_gate="off"), "fa4-a2-nogate_tis_s1234", ("512", None, "4", None)),
        # the README section 5 commands
        (
            dict(level="sync", steps_per_rollout=4, backend="megatron", rollout_precision="fp8"),
            "mg-sync-spr4-fp8_tis_s1234",
            ("128", "4", None, None),
        ),
        (
            dict(level="one-step", steps_per_rollout=4, backend="megatron", rollout_precision="fp8"),
            "mg-one-step-a2-spr4-fp8_tis_s1234",
            ("128", "4", None, None),
        ),
        (
            dict(level="fully-async", staleness=2, submit_gate="off", backend="megatron", rollout_precision="fp8"),
            "mg-fa2-a2-nogate-fp8_tis_s1234",
            ("512", None, "2", None),
        ),
    ],
)
def test_names_and_flags(R, kw, name, flags):
    got_name, got = _build(R, **kw)
    assert got_name == name
    assert tuple(got.values()) == flags


def test_rejects_gate_with_several_steps(R):
    with pytest.raises(AssertionError, match="one optimizer step per rollout"):
        R.ScriptArgs(level="fully-async", steps_per_rollout=4, submit_gate="on")


def test_rejects_k_not_dividing_the_batch(R):
    with pytest.raises(AssertionError, match="must divide"):
        R.ScriptArgs(level="sync", steps_per_rollout=3)


@pytest.mark.parametrize(
    "kw,name",
    [
        (dict(level="sync"), "mg-sync-fp8-kv8_tis_s1234"),
        (dict(level="one-step"), "mg-one-step-a2-fp8-kv8_tis_s1234"),
        (dict(level="fully-async", staleness=2), "mg-fa2-a2-fp8-kv8_tis_s1234"),
        (dict(level="fully-async", staleness=4), "mg-fa4-a2-fp8-kv8_tis_s1234"),
        (dict(level="fully-async", staleness=4, steps_per_rollout=2), "mg-fa4-a2-spr2-fp8-kv8_tis_s1234"),
    ],
)
def test_fp8_kv_cache(R, kw, name):
    args = R.ScriptArgs(backend="megatron", rollout_precision="fp8", kv_cache_dtype="fp8_e4m3", **kw)
    train_args, _, _ = R.build_train_args(args)
    assert args.exp_name == name
    assert _flag(train_args, "sglang-kv-cache-dtype") == "fp8_e4m3"
    assert _flag(train_args, "sglang-attention-backend") == "fa3"


def test_kv_cache_default_unchanged(R):
    args = R.ScriptArgs(backend="megatron", rollout_precision="fp8", level="fully-async", staleness=4)
    train_args, _, _ = R.build_train_args(args)
    assert args.exp_name == "mg-fa4-a2-fp8_tis_s1234"
    assert _flag(train_args, "sglang-kv-cache-dtype") is None


def test_strict_rejects_fp8_kv(R):
    with pytest.raises(AssertionError, match="BF16 KV cache"):
        R.ScriptArgs(level="strict", kv_cache_dtype="fp8_e4m3")
