#!/usr/bin/env python3
"""Check that a Megatron HF export holds the plain BF16 model that eval_checkpoints.sh serves it as.

    python scripts/check_hf_export.py <run>/hf/rollout_0000299 [reference_hf_dir]

FP8-rollout runs export through a Megatron-Bridge built from the FP8 checkpoint; the bridge's default
export dtype is BF16 and the trainer's weights are BF16, so the export should be BF16. It is served
under the BF16 SFT config, which would silently misread FP8 tensors, so this checks instead of trusting
it: every tensor is BF16 (or F32), there is no FP8 tensor and no *_scale_inv / *.weight_scale companion,
and the tensor names and shapes equal the reference checkpoint's (default: the BF16 SFT model).
Reads only the safetensors headers. Exit code 1 on any mismatch.
"""

from __future__ import annotations

import json
import struct
import sys
from collections import Counter
from pathlib import Path

DEFAULT_REFERENCE = "/work/ckpt/Math_Qwen3-4B-Instruct-2507_SFT"
ALLOWED_DTYPES = {"BF16", "F32"}


def read_headers(model_dir: Path) -> dict[str, dict]:
    tensors: dict[str, dict] = {}
    files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        raise SystemExit(f"{model_dir}: no *.safetensors")
    for path in files:
        with path.open("rb") as f:
            (length,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(length))
        header.pop("__metadata__", None)
        for name, info in header.items():
            if name in tensors:
                raise SystemExit(f"{model_dir}: tensor {name} appears in more than one file")
            tensors[name] = {"dtype": info["dtype"], "shape": info["shape"], "file": path.name}
    return tensors


def check(export_dir: Path, reference_dir: Path | None) -> list[str]:
    problems = []
    tensors = read_headers(export_dir)
    dtypes = Counter(t["dtype"] for t in tensors.values())
    print(f"{export_dir}: {len(tensors)} tensors, dtypes {dict(dtypes)}")
    bad_dtype = [n for n, t in tensors.items() if t["dtype"] not in ALLOWED_DTYPES]
    if bad_dtype:
        problems.append(f"{len(bad_dtype)} tensors not BF16/F32, e.g. {bad_dtype[0]} ({tensors[bad_dtype[0]]['dtype']})")
    scales = [n for n in tensors if n.endswith("_scale_inv") or n.endswith(".weight_scale") or n.endswith(".input_scale")]
    if scales:
        problems.append(f"{len(scales)} quantization scale tensors, e.g. {scales[0]}")
    index = export_dir / "model.safetensors.index.json"
    if index.exists():
        weight_map = json.loads(index.read_text())["weight_map"]
        missing = sorted(set(weight_map.values()) - {t["file"] for t in tensors.values()})
        if missing:
            problems.append(f"index names files that are not there: {missing}")
        if set(weight_map) != set(tensors):
            problems.append("index weight_map and the safetensors headers list different tensors")
    if reference_dir is not None and reference_dir.is_dir():
        reference = read_headers(reference_dir)
        # Qwen3-4B ties lm_head to the embedding; a bridge may or may not write the tied copy, and SGLang
        # ignores it under tie_word_embeddings, so it does not count as a difference.
        tied = {"lm_head.weight"}
        only_export = sorted(set(tensors) - set(reference) - tied)
        only_reference = sorted(set(reference) - set(tensors) - tied)
        if only_export:
            problems.append(f"{len(only_export)} tensors not in {reference_dir}, e.g. {only_export[0]}")
        if only_reference:
            problems.append(f"{len(only_reference)} tensors of {reference_dir} missing, e.g. {only_reference[0]}")
        shape_diff = [n for n in set(tensors) & set(reference) if tensors[n]["shape"] != reference[n]["shape"]]
        if shape_diff:
            problems.append(f"{len(shape_diff)} shapes differ from {reference_dir}, e.g. {shape_diff[0]}")
    elif reference_dir is not None:
        print(f"[note] reference {reference_dir} not found, names and shapes not compared")
    return problems


def main() -> None:
    if len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    export_dir = Path(sys.argv[1])
    reference_dir = Path(sys.argv[2] if len(sys.argv) == 3 else DEFAULT_REFERENCE)
    problems = check(export_dir, reference_dir)
    for p in problems:
        print(f"[error] {p}", file=sys.stderr)
    if problems:
        raise SystemExit(f"{export_dir} is not a plain BF16 export of the reference model; not evaluating it")
    print("ok: plain BF16 export")


if __name__ == "__main__":
    main()
