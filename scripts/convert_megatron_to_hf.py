#!/usr/bin/env python3
"""Convert a miles Megatron torch_dist checkpoint of a dense Qwen2/Qwen3 model to a BF16 HF checkpoint.

    python scripts/convert_megatron_to_hf.py --input-dir <run>/iter_0000299 --output-dir out \
        --origin-hf-dir /work/ckpt/Math_Qwen3-4B-Instruct-2507_SFT [--compare-export <run>/hf/rollout_0000299]

Why not miles' tools/convert_torch_dist_to_hf.py: it reads the Megatron args from <ckpt>/common.pt, and
miles' Megatron saves have none (only __*_0.distcp, .metadata, metadata.json). Everything the mapping
needs (hidden size, heads, KV groups, head dim, vocab size) is in the HF config, so this reads only the
model tensors with torch.distributed.checkpoint and maps them with the same rules as miles'
megatron_to_hf/qwen2.py (used for qwen3 too), dropping Megatron's vocab padding. Tensors keep their
dtype (BF16 from the trainer); config, tokenizer and the rest come from --origin-hf-dir.

--compare-export checks the result against the --save-hf export of the same step, the same weights
written through Megatron-Bridge: tensors the export holds in BF16 must match exactly, and its block-wise
FP8 weights (FP8-rollout runs), dequantized with their *_scale_inv, to within FP8 rounding. A mapping
error (e.g. a wrong QKV split) is off by O(1), so this catches it on real data before anything is served.
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
import shutil
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from safetensors.torch import load_file, save_file

MODEL_PREFIXES = ("embedding.", "decoder.", "output_layer.")
SHARD_BYTES = 5 * 1024**3
FP8_BLOCK = 128
# Relative Frobenius error allowed against the export: FP8 e4m3 rounds to 3 mantissa bits (block scales
# keep values in range), which gives ~2-3%; a wrong mapping gives ~100%.
FP8_TOL = 0.08
EXACT_TOL = 1e-3


class _Dummy:
    def __init__(self, *args, **kwargs):
        pass


class _Unpickler(pickle.Unpickler):
    """.metadata pickles Megatron classes; they are not needed (nor importable outside the trainer)."""

    def find_class(self, module, name):
        if module.startswith("megatron") or module.startswith("miles"):
            return _Dummy
        return super().find_class(module, name)


class _Reader(dcp.FileSystemReader):
    def read_metadata(self):
        with open(Path(self.path) / ".metadata", "rb") as f:
            metadata = _Unpickler(f).load()
        if getattr(metadata, "storage_meta", None) is None:
            metadata.storage_meta = dcp.StorageMeta()
        metadata.storage_meta.load_id = self.load_id
        if metadata.planner_data is None:
            metadata.planner_data = {}
        return metadata


def _strip(key: str) -> str:
    while key.startswith(("module.", "model.")):
        key = key.split(".", 1)[1]
    return key


def load_model_tensors(input_dir: Path) -> dict[str, torch.Tensor]:
    reader = _Reader(str(input_dir))
    metadata = reader.read_metadata()
    state_dict = {}
    for key, meta in metadata.state_dict_metadata.items():
        if not isinstance(meta, dcp.metadata.TensorStorageMetadata):
            continue
        if "optimizer" in key or key.endswith("_extra_state") or not _strip(key).startswith(MODEL_PREFIXES):
            continue
        state_dict[key] = torch.empty(meta.size, dtype=meta.properties.dtype)
    if not state_dict:
        raise SystemExit(f"{input_dir}: no model tensors in .metadata")
    dcp.load(state_dict, storage_reader=reader, planner=dcp.DefaultLoadPlanner(allow_partial_load=True), no_dist=True)
    return {_strip(k): v for k, v in state_dict.items()}


def _per_layer(name: str, param: torch.Tensor, num_layers: int):
    """Megatron stacks the layers of a block into one tensor (decoder.layers.<rest>, layer axis first);
    older saves have decoder.layers.<i>.<rest>."""
    if not name.startswith("decoder.layers."):
        yield name, param
        return
    rest = name[len("decoder.layers."):]
    if re.match(r"\d+\.", rest):
        yield name, param
        return
    if param.shape[0] != num_layers:
        raise SystemExit(f"{name}: expected {num_layers} stacked layers, got shape {tuple(param.shape)}")
    for i in range(num_layers):
        yield f"decoder.layers.{i}.{rest}", param[i]


def to_hf(name: str, param: torch.Tensor, cfg: dict) -> list[tuple[str, torch.Tensor]]:
    hidden = cfg["hidden_size"]
    heads = cfg["num_attention_heads"]
    groups = cfg.get("num_key_value_heads", heads)
    head_dim = cfg.get("head_dim") or hidden // heads
    vocab = cfg["vocab_size"]
    if name == "embedding.word_embeddings.weight":
        return [("model.embed_tokens.weight", param[:vocab])]
    if name == "output_layer.weight":
        return [("lm_head.weight", param[:vocab])]
    if name == "decoder.final_layernorm.weight":
        return [("model.norm.weight", param)]
    match = re.fullmatch(r"decoder\.layers\.(\d+)\.(.+)", name)
    if not match:
        raise SystemExit(f"unknown Megatron tensor {name}")
    i, rest = match.groups()
    p = f"model.layers.{i}"
    if rest == "self_attention.linear_qkv.weight":
        # per KV group: heads/groups query heads, then one key head, then one value head
        qkv = param.view(groups, heads // groups + 2, head_dim, hidden)
        q, k, v = torch.split(qkv, [heads // groups, 1, 1], dim=1)
        return [
            (f"{p}.self_attn.q_proj.weight", q.reshape(-1, hidden)),
            (f"{p}.self_attn.k_proj.weight", k.reshape(-1, hidden)),
            (f"{p}.self_attn.v_proj.weight", v.reshape(-1, hidden)),
        ]
    if rest == "self_attention.linear_qkv.bias":
        qkv = param.view(groups, -1)
        q, k, v = torch.split(qkv, [heads // groups * head_dim, head_dim, head_dim], dim=1)
        return [(f"{p}.self_attn.{n}_proj.bias", t.reshape(-1)) for n, t in (("q", q), ("k", k), ("v", v))]
    if rest == "mlp.linear_fc1.weight":
        gate, up = param.chunk(2, dim=0)
        return [(f"{p}.mlp.gate_proj.weight", gate), (f"{p}.mlp.up_proj.weight", up)]
    simple = {
        "self_attention.linear_proj.weight": "self_attn.o_proj.weight",
        "mlp.linear_fc2.weight": "mlp.down_proj.weight",
        "self_attention.linear_qkv.layer_norm_weight": "input_layernorm.weight",
        "input_layernorm.weight": "input_layernorm.weight",
        "mlp.linear_fc1.layer_norm_weight": "post_attention_layernorm.weight",
        "pre_mlp_layernorm.weight": "post_attention_layernorm.weight",
        "self_attention.q_layernorm.weight": "self_attn.q_norm.weight",
        "self_attention.k_layernorm.weight": "self_attn.k_norm.weight",
    }
    if rest in simple:
        return [(f"{p}.{simple[rest]}", param)]
    raise SystemExit(f"unknown Megatron tensor {name}")


def convert(input_dir: Path, cfg: dict) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for name, param in load_model_tensors(input_dir).items():
        for layer_name, layer_param in _per_layer(name, param, cfg["num_hidden_layers"]):
            for hf_name, hf_param in to_hf(layer_name, layer_param, cfg):
                if hf_name in out:
                    raise SystemExit(f"{hf_name} produced twice")
                out[hf_name] = hf_param.contiguous().clone()
    if cfg.get("tie_word_embeddings"):
        out.pop("lm_head.weight", None)
    return out


def save(tensors: dict[str, torch.Tensor], output_dir: Path, origin: Path) -> None:
    output_dir.mkdir(parents=True)
    shards, size = [{}], 0
    for name in sorted(tensors):
        nbytes = tensors[name].numel() * tensors[name].element_size()
        if size and size + nbytes > SHARD_BYTES:
            shards.append({})
            size = 0
        shards[-1][name] = tensors[name]
        size += nbytes
    weight_map = {}
    for i, shard in enumerate(shards, 1):
        filename = f"model-{i:05d}-of-{len(shards):05d}.safetensors"
        save_file(shard, str(output_dir / filename), metadata={"format": "pt"})
        weight_map.update({name: filename for name in shard})
    total = sum(t.numel() * t.element_size() for t in tensors.values())
    (output_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}, indent=2)
    )
    for f in origin.iterdir():
        if f.is_file() and not f.name.endswith(".safetensors") and f.name != "model.safetensors.index.json":
            shutil.copy(f, output_dir / f.name)


def _load_dir(model_dir: Path) -> dict[str, torch.Tensor]:
    tensors = {}
    for f in sorted(model_dir.glob("*.safetensors")):
        tensors.update(load_file(str(f)))
    return tensors


def _dequant(weight: torch.Tensor, scale_inv: torch.Tensor) -> torch.Tensor:
    rows, cols = weight.shape
    scale = scale_inv.float().repeat_interleave(FP8_BLOCK, 0).repeat_interleave(FP8_BLOCK, 1)[:rows, :cols]
    return weight.float() * scale


def compare(converted: dict[str, torch.Tensor], export_dir: Path) -> list[str]:
    export = _load_dir(export_dir)
    problems, worst = [], {"exact": 0.0, "fp8": 0.0}
    for name, ref in export.items():
        if name.endswith("_scale_inv") or name not in converted:
            continue
        ours = converted[name].float()
        if ref.dtype == torch.float8_e4m3fn:
            ref, kind, tol = _dequant(ref, export[f"{name}_scale_inv"]), "fp8", FP8_TOL
        else:
            ref, kind, tol = ref.float(), "exact", EXACT_TOL
        if ours.shape != ref.shape:
            problems.append(f"{name}: shape {tuple(ours.shape)} vs export {tuple(ref.shape)}")
            continue
        err = ((ours - ref).norm() / ref.norm().clamp_min(1e-12)).item()
        worst[kind] = max(worst[kind], err)
        if err > tol:
            problems.append(f"{name}: relative error {err:.3g} vs the export ({kind}, allowed {tol})")
    compared = [n for n in export if not n.endswith("_scale_inv") and n in converted]
    print(f"compared {len(compared)} tensors with {export_dir}: worst relative error "
          f"{worst['exact']:.2g} (BF16 tensors), {worst['fp8']:.2g} (FP8 tensors, dequantized)")
    if not compared:
        problems.append("no tensor names in common with the export")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--origin-hf-dir", type=Path, required=True)
    parser.add_argument("--compare-export", type=Path)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise SystemExit(f"{args.output_dir} exists")
    cfg = json.loads((args.origin_hf_dir / "config.json").read_text())
    if cfg.get("num_experts") or cfg.get("num_local_experts"):
        raise SystemExit("MoE models are not handled here")
    tensors = convert(args.input_dir, cfg)
    print(f"{args.input_dir}: {len(tensors)} HF tensors, dtypes {sorted({str(t.dtype) for t in tensors.values()})}")
    if args.compare_export is not None:
        problems = compare(tensors, args.compare_export)
        if problems:
            for p in problems[:20]:
                print(f"[error] {p}")
            raise SystemExit(f"{args.input_dir} does not match {args.compare_export}; not writing it")
    save(tensors, args.output_dir, args.origin_hf_dir)
    print(f"saved to {args.output_dir}")


if __name__ == "__main__":
    main()
