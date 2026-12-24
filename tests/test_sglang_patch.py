"""scripts/patch_sglang_fp8.py: patch only the dtype-alignment casts, idempotently."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from patch_sglang_fp8 import patch  # noqa: E402

QWEN3 = """\
class Qwen3Attention:
    def forward(self, positions, hidden_states, forward_batch):
        if (
            should_force_bfloat16_dense_tensor_math()
            or hidden_states.dtype != self.qkv_proj.weight.dtype
        ):
            hidden_states = hidden_states.to(self.qkv_proj.weight.dtype)
        keep = self.qkv_proj.weight.dtype  # not part of the cast
"""
QWEN2 = """\
class Qwen2MLP:
    def forward(self, x, forward_batch=None):
        if isinstance(x, torch.Tensor) and (
            should_force_bfloat16_dense_tensor_math()
            or x.dtype != self.gate_up_proj.weight.dtype
        ):
            x = x.to(self.gate_up_proj.weight.dtype)
"""


def _setup(tmp_path):
    (tmp_path / "qwen3.py").write_text(QWEN3)
    (tmp_path / "qwen2.py").write_text(QWEN2)
    return tmp_path


def test_patches_only_the_casts(tmp_path):
    d = _setup(tmp_path)
    report = patch(d)
    assert all("patched 2 sites" in r for r in report), report
    q3 = (d / "qwen3.py").read_text()
    assert "!= self.qkv_proj.params_dtype" in q3
    assert ".to(self.qkv_proj.params_dtype)" in q3
    assert "keep = self.qkv_proj.weight.dtype" in q3
    q2 = (d / "qwen2.py").read_text()
    assert "!= self.gate_up_proj.params_dtype" in q2 and ".to(self.gate_up_proj.params_dtype)" in q2
    assert (d / "qwen3.py.orig").read_text() == QWEN3
    assert (d / "qwen2.py.orig").read_text() == QWEN2


def test_idempotent_and_check(tmp_path):
    d = _setup(tmp_path)
    assert all("NEEDS PATCH" in r for r in patch(d, check_only=True))
    assert (d / "qwen3.py").read_text() == QWEN3  # check-only writes nothing
    patch(d)
    once = (d / "qwen3.py").read_text()
    assert all("already patched" in r for r in patch(d))
    assert (d / "qwen3.py").read_text() == once
    assert (d / "qwen3.py.orig").read_text() == QWEN3  # backup keeps the original


def test_unknown_source_is_reported(tmp_path):
    (tmp_path / "qwen3.py").write_text("x = 1\n")
    (tmp_path / "qwen2.py").write_text("x = 1\n")
    assert all("pattern not found" in r for r in patch(tmp_path))
