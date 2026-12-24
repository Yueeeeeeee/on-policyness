"""Make the image's SGLang serve block-wise FP8 Qwen3 checkpoints. run_retool.py applies this before
every --rollout-precision fp8 launch, so you never need to run it by hand.

    python scripts/patch_sglang_fp8.py            # patch the SGLang this python imports
    python scripts/patch_sglang_fp8.py --check    # report only; exit 1 if a patch is still needed

The bug is in miles' SGLang fork (sglang-miles, "True on-policy training", 0feda416). It is present in
radixark/miles:dev-202612180536 (SGLang 6fbfaf2) and dev-202612232259 (v1.0.1). Qwen3Attention.forward
and Qwen2MLP.forward (Qwen3 reuses this MLP) align the activation dtype to the projection's weight:

    if should_force_bfloat16_dense_tensor_math() or x.dtype != self.qkv_proj.weight.dtype:
        x = x.to(self.qkv_proj.weight.dtype)

The cast exists to turn true-on-policy RMSNorm's fp32 output back into bf16. An FP8 checkpoint's weight
dtype is float8_e4m3fn, so the cast turns the bf16 activation into a bare fp8 tensor with no scale. The
block-FP8 GEMM then tries to quantize that input and fails `assert in_dtype in _SUPPORTED_INPUT_DTYPES`
(per_token_group_quant.py) during the first forward, i.e. at CUDA-graph capture. This happens with Qwen's
own Qwen3-4B-Instruct-2507-FP8 too.

The fix casts to the layer's params_dtype instead. params_dtype is the model dtype (bf16), including for
FP8 layers. For BF16 checkpoints params_dtype equals weight.dtype, so nothing changes there. Each file
is backed up once to <file>.orig. Re-running is a no-op.
"""

from __future__ import annotations

import argparse
import importlib.util
import re
import sys
from pathlib import Path

# (file under sglang/srt/models, projection whose weight dtype is the cast target)
TARGETS = (("qwen3.py", "qkv_proj"), ("qwen2.py", "gate_up_proj"))


def _pattern(proj: str) -> re.Pattern:
    # Only the comparison and the cast of the dtype-alignment block, not other uses of weight.dtype.
    return re.compile(rf"(!= |\.to\()self\.{proj}\.weight\.dtype")


def sglang_models_dir() -> Path:
    spec = importlib.util.find_spec("sglang")  # locates the package without importing it
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("sglang is not importable from this python")
    return Path(next(iter(spec.submodule_search_locations))) / "srt" / "models"


def patch(models_dir: Path, check_only: bool = False) -> list[str]:
    """Return one status line per target. Raises if a file is missing."""
    report = []
    for fname, proj in TARGETS:
        path = models_dir / fname
        src = path.read_text()
        new, n = _pattern(proj).subn(rf"\1self.{proj}.params_dtype", src)
        if n == 0:
            done = f"self.{proj}.params_dtype" in src
            report.append(f"{path}: {'already patched' if done else 'pattern not found (SGLang changed?)'}")
            continue
        if check_only:
            report.append(f"{path}: NEEDS PATCH ({n} sites)")
            continue
        backup = path.with_name(path.name + ".orig")
        if not backup.exists():
            backup.write_text(src)
        path.write_text(new)
        report.append(f"{path}: patched {n} sites (backup {backup.name})")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="report only; exit 1 if a patch is still needed")
    ap.add_argument("--models-dir", type=Path, default=None, help="sglang/srt/models (default: auto-detect)")
    a = ap.parse_args()
    report = patch(a.models_dir or sglang_models_dir(), check_only=a.check)
    print("\n".join(report))
    return 1 if a.check and any("NEEDS PATCH" in r for r in report) else 0


if __name__ == "__main__":
    sys.exit(main())
