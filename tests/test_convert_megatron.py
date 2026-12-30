"""scripts/convert_megatron_to_hf.py on a real torch.distributed.checkpoint save of a tiny Qwen3."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from safetensors.torch import load_file  # noqa: E402

from megatron_fixture import CFG, fp8_export, hf_tensors, write_hf, write_torch_dist  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CONVERT = REPO / "scripts" / "convert_megatron_to_hf.py"


def _convert(td: Path, out: Path, origin: Path, export: Path | None = None) -> subprocess.CompletedProcess:
    cmd = [sys.executable, str(CONVERT), "--input-dir", str(td), "--output-dir", str(out), "--origin-hf-dir", str(origin)]
    if export is not None:
        cmd += ["--compare-export", str(export)]
    return subprocess.run(cmd, capture_output=True, text=True)


def _load(d: Path) -> dict:
    out = {}
    for f in d.glob("*.safetensors"):
        out |= load_file(str(f))
    return out


@pytest.fixture
def model(tmp_path):
    hf = hf_tensors()
    origin = write_hf(tmp_path / "sft", hf)
    td = write_torch_dist(tmp_path / "run" / "iter_0000299", hf)
    return tmp_path, hf, origin, td


def test_roundtrip_is_bitwise(model):
    tmp, hf, origin, td = model
    r = _convert(td, tmp / "out", origin)
    assert r.returncode == 0, r.stdout + r.stderr
    got = _load(tmp / "out")
    assert set(got) == set(hf)  # vocab padding dropped, no lm_head (tied), optimizer state ignored
    for name, ref in hf.items():
        assert got[name].dtype == torch.bfloat16
        assert torch.equal(got[name], ref), name
    assert (tmp / "out" / "config.json").read_text() == (origin / "config.json").read_text()
    assert (tmp / "out" / "model.safetensors.index.json").exists()


def test_passes_against_its_fp8_export(model):
    tmp, hf, origin, td = model
    export = write_hf(tmp / "export", fp8_export(hf), {**CFG, "quantization_config": {"quant_method": "fp8"}})
    r = _convert(td, tmp / "out", origin, export)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "FP8 tensors, dequantized" in r.stdout


def test_fp8_export_catches_a_wrong_mapping(model):
    tmp, hf, origin, td = model
    # an export whose q and k heads are swapped stands in for a converter that splits QKV wrongly
    wrong = dict(hf)
    wrong["model.layers.1.self_attn.q_proj.weight"] = hf["model.layers.1.self_attn.q_proj.weight"].roll(8, dims=0)
    export = write_hf(tmp / "export", fp8_export(wrong))
    r = _convert(td, tmp / "out", origin, export)
    assert r.returncode != 0
    assert "model.layers.1.self_attn.q_proj.weight: relative error" in r.stdout
    assert not (tmp / "out").exists()


def test_bf16_export_must_match_exactly(model):
    tmp, hf, origin, td = model
    off = dict(hf)
    off["model.norm.weight"] = hf["model.norm.weight"] * 1.1
    r = _convert(td, tmp / "out", origin, write_hf(tmp / "export", off))
    assert r.returncode != 0 and "model.norm.weight" in r.stdout
