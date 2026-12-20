"""Prepare the two checkpoints the Megatron branch needs, from the BF16 ReTool SFT checkpoint.

    python scripts/prepare_megatron.py            # both
    python scripts/prepare_megatron.py --skip-fp8 # torch_dist only (BF16 rollout runs)

1. <hf>_torch_dist: the BF16 trainer weights (--ref-load), via miles' tools/convert_hf_to_torch_dist.py
   on all GPUs of the node. Skipped when already converted.
2. <hf>-FP8: what SGLang serves for --rollout-precision fp8. Block-wise e4m3 with 128x128 blocks, the
   layout of Qwen's own Qwen3-4B-FP8 and the one miles re-quantizes to at every weight sync, so step 0
   and every later step serve the same format.
"""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import typer

from miles.true_on_policy import get_megatron_model_type
from miles.utils.external_utils import command_utils


@dataclass
class PrepareArgs(command_utils.ExecuteTrainConfig):
    hf_checkpoint: str = "/work/ckpt/Math_Qwen3-4B-Instruct-2507_SFT"
    model_name: str = "Qwen3-4B-Instruct-2507"
    num_gpus_per_node: int = 8
    skip_fp8: bool = False
    skip_torch_dist: bool = False


@command_utils.dataclass_cli
def main(args: PrepareArgs):
    hf = Path(args.hf_checkpoint)
    assert (hf / "config.json").is_file(), f"{hf} is not an HF checkpoint"
    if json.loads((hf / "config.json").read_text()).get("quantization_config"):
        sys.exit(f"{hf} is already quantized; point --hf-checkpoint at the BF16 SFT checkpoint")

    if not args.skip_torch_dist:
        U = args.create_backend()
        # writes <parent>/<name>_torch_dist, i.e. /work/ckpt/Math_Qwen3-4B-Instruct-2507_SFT_torch_dist
        U.convert_checkpoint(
            model_name=hf.name,
            megatron_model_type=get_megatron_model_type(args.model_name),
            num_gpus_per_node=args.num_gpus_per_node,
            dir_dst=str(hf.parent),
            hf_checkpoint=str(hf),
        )
        print(f"[prepare] torch_dist -> {hf.parent / (hf.name + '_torch_dist')}")

    if not args.skip_fp8:
        fp8 = hf.parent / f"{hf.name}-FP8"
        if (fp8 / "config.json").is_file() and json.loads((fp8 / "config.json").read_text()).get("quantization_config"):
            print(f"[prepare] {fp8} exists, skipping")
        else:
            tool = Path(command_utils.repo_base_dir) / "tools" / "convert_hf_to_fp8.py"
            subprocess.run(
                [sys.executable, str(tool), "--model-dir", str(hf), "--save-dir", str(fp8),
                 "--strategy", "block", "--block-size", "128", "128"],
                check=True,
            )
        qc = json.loads((fp8 / "config.json").read_text()).get("quantization_config")
        print(f"[prepare] fp8 -> {fp8}  quantization_config={qc}")


if __name__ == "__main__":
    typer.run(main)
