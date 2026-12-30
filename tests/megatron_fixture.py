"""A tiny Qwen3-shaped model written the way miles' Megatron saves it, for the converter / eval tests.

The HF tensors are random; the torch_dist checkpoint is built from them with the inverse of the mapping
(layers stacked on a leading axis, QKV interleaved per KV group, gate/up concatenated, vocab padded),
plus the non-model entries a real save has. The --save-hf export of an FP8-rollout run is the same
weights with the linear layers block-quantized to FP8.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from safetensors.torch import save_file

CFG = {
    "architectures": ["Qwen3ForCausalLM"],
    "model_type": "qwen3",
    "hidden_size": 16,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 8,  # != hidden_size / heads, as in Qwen3-4B (2560 / 32 = 80, head_dim 128)
    "intermediate_size": 24,
    "num_hidden_layers": 3,
    "vocab_size": 50,
    "tie_word_embeddings": True,
    "torch_dtype": "bfloat16",
}
PADDED_VOCAB = 64
LINEAR = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def hf_tensors(seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    h, hd, heads, kv, inter = CFG["hidden_size"], CFG["head_dim"], CFG["num_attention_heads"], CFG["num_key_value_heads"], CFG["intermediate_size"]

    def r(*shape):
        return torch.randn(*shape, generator=g).to(torch.bfloat16)

    t = {"model.embed_tokens.weight": r(CFG["vocab_size"], h), "model.norm.weight": r(h)}
    for i in range(CFG["num_hidden_layers"]):
        p = f"model.layers.{i}"
        t |= {
            f"{p}.self_attn.q_proj.weight": r(heads * hd, h),
            f"{p}.self_attn.k_proj.weight": r(kv * hd, h),
            f"{p}.self_attn.v_proj.weight": r(kv * hd, h),
            f"{p}.self_attn.o_proj.weight": r(h, heads * hd),
            f"{p}.self_attn.q_norm.weight": r(hd),
            f"{p}.self_attn.k_norm.weight": r(hd),
            f"{p}.mlp.gate_proj.weight": r(inter, h),
            f"{p}.mlp.up_proj.weight": r(inter, h),
            f"{p}.mlp.down_proj.weight": r(h, inter),
            f"{p}.input_layernorm.weight": r(h),
            f"{p}.post_attention_layernorm.weight": r(h),
        }
    return t


def megatron_state(hf: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    h, hd, heads, kv = CFG["hidden_size"], CFG["head_dim"], CFG["num_attention_heads"], CFG["num_key_value_heads"]
    layers = []
    for i in range(CFG["num_hidden_layers"]):
        p = f"model.layers.{i}"
        q = hf[f"{p}.self_attn.q_proj.weight"].view(kv, heads // kv, hd, h)
        k = hf[f"{p}.self_attn.k_proj.weight"].view(kv, 1, hd, h)
        v = hf[f"{p}.self_attn.v_proj.weight"].view(kv, 1, hd, h)
        layers.append({
            "self_attention.linear_qkv.weight": torch.cat([q, k, v], dim=1).reshape(-1, h),
            "self_attention.linear_qkv.layer_norm_weight": hf[f"{p}.input_layernorm.weight"],
            "self_attention.q_layernorm.weight": hf[f"{p}.self_attn.q_norm.weight"],
            "self_attention.k_layernorm.weight": hf[f"{p}.self_attn.k_norm.weight"],
            "self_attention.linear_proj.weight": hf[f"{p}.self_attn.o_proj.weight"],
            "mlp.linear_fc1.weight": torch.cat([hf[f"{p}.mlp.gate_proj.weight"], hf[f"{p}.mlp.up_proj.weight"]]),
            "mlp.linear_fc1.layer_norm_weight": hf[f"{p}.post_attention_layernorm.weight"],
            "mlp.linear_fc2.weight": hf[f"{p}.mlp.down_proj.weight"],
        })
    emb = torch.zeros(PADDED_VOCAB, h, dtype=torch.bfloat16)
    emb[: CFG["vocab_size"]] = hf["model.embed_tokens.weight"]
    state = {
        "embedding.word_embeddings.weight": emb,
        "decoder.final_layernorm.weight": hf["model.norm.weight"],
        # what a real save carries besides the model, all to be ignored
        "optimizer.state.exp_avg.decoder.final_layernorm.weight": torch.zeros(h),
    }
    for key in layers[0]:
        state[f"decoder.layers.{key}"] = torch.stack([layer[key] for layer in layers])
    return state


def write_torch_dist(path: Path, hf: dict[str, torch.Tensor]) -> Path:
    """<run>/iter_<rollout id>: __0_0.distcp, .metadata, metadata.json; no common.pt (as miles saves)."""
    path.mkdir(parents=True)
    dcp.save(megatron_state(hf), storage_writer=dcp.FileSystemWriter(str(path)), no_dist=True)
    (path / "metadata.json").write_text('{"sharded_backend": "torch_dist", "sharded_backend_version": 1}')
    return path


def write_hf(path: Path, tensors: dict[str, torch.Tensor], config: dict | None = None) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(path / "model.safetensors"))
    (path / "config.json").write_text(json.dumps(config if config is not None else CFG))
    (path / "tokenizer.json").write_text("{}")
    return path


def fp8_export(hf: dict[str, torch.Tensor], block: int = 128) -> dict[str, torch.Tensor]:
    """Block-wise FP8 as Megatron-Bridge writes it for an FP8-rollout run: weight + weight_scale_inv."""
    out = {}
    for name, w in hf.items():
        if not any(f".{n}.weight" in name for n in LINEAR):
            out[name] = w
            continue
        rows, cols = w.shape
        br, bc = -(-rows // block), -(-cols // block)
        scale_inv = torch.empty(br, bc)
        q = torch.empty(rows, cols, dtype=torch.float8_e4m3fn)
        for i in range(br):
            for j in range(bc):
                blk = w[i * block:(i + 1) * block, j * block:(j + 1) * block].float()
                s = blk.abs().max().clamp_min(1e-12) / 448.0
                scale_inv[i, j] = s
                q[i * block:(i + 1) * block, j * block:(j + 1) * block] = (blk / s).to(torch.float8_e4m3fn)
        out[name] = q
        out[f"{name}_scale_inv"] = scale_inv
    return out
