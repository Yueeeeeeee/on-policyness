"""Launch one ReTool GRPO run on miles at a chosen on-policyness level.

    python scripts/run_retool.py --level strict                       # (1) zero train/inference mismatch
    python scripts/run_retool.py --level sync                         # (2) ordinary synchronous RL
    python scripts/run_retool.py --level one-step                     # (3) staleness exactly 1
    python scripts/run_retool.py --level fully-async --staleness 4    # (4) staleness <= N, continuous rollout

Every level shares one recipe (MRPD's ReTool expert: Qwen3-4B-Instruct-2507 + ReTool SFT, GRPO,
64 prompts x 8 samples, one optimizer step per rollout, 16k-token trajectories, up to 16 tool calls)
on the same 8 GPUs, the same FSDP trainer and the same attention kernels. Only what defines the level
changes:

  level        entry           placement                 weights seen by rollout k     extra
  strict       train.py        colocated, 8 GPUs         theta_k                        deterministic, batch-invariant kernels,
                                                                                        rollout log-probs re-scored by prefill
  sync         train.py        colocated, 8 GPUs         theta_k
  one-step     train_async.py  actor A / rollout 8-A     theta_{k-1}, whole trajectory  rollout k+1 overlaps training on k
  fully-async  train_async.py  actor A / rollout 8-A     theta_{k-N..k-1}, may change   generation never stops; in-flight
                 --fully-async                            mid-trajectory                 requests keep going across updates

The off-policy correction (--correction, default tis: PPO clip 0.2/0.28 against the trainer's recompute
plus a truncated IS weight at 2.0) is held fixed across levels. Under `strict` the trainer's and the
engine's log-probs are bitwise equal, so all three choices coincide there.

Megatron branch (--backend megatron): BF16 vs FP8 rollout x sync vs one-step, plus FP8 fully-async.
FP8 rollout is only available on Megatron (FSDP rejects FP8 checkpoints and does not quantize at
weight sync). SGLang loads the block-wise FP8 checkpoint (scripts/prepare_megatron.py makes it), the
trainer stays BF16 from the torch_dist checkpoint, and every weight sync re-quantizes to 128x128 FP8
blocks.

    python scripts/run_retool.py --backend megatron --level sync
    python scripts/run_retool.py --backend megatron --level sync     --rollout-precision fp8
    python scripts/run_retool.py --backend megatron --level one-step --rollout-precision fp8   # --actor-gpus 2 by default
    python scripts/run_retool.py --backend megatron --level fully-async --staleness 2 --rollout-precision fp8
    # k optimizer steps per rollout batch (512 / k samples each); Megatron passes --max-weight-staleness N*k
    python scripts/run_retool.py --backend megatron --level fully-async --staleness 2 --steps-per-rollout 4 --rollout-precision fp8
    # FP8 KV cache on top of FP8 weights (FP8 attention on fa3)
    python scripts/run_retool.py --backend megatron --level fully-async --staleness 4 --rollout-precision fp8 --kv-cache-dtype fp8_e4m3

Run directories (also the W&B name): <level>[-a<actor_gpus> for async][-spr<k> | -nogate]_<correction>_s<seed>,
with fully-async written fa<N> (N = --staleness), prefixed mg- and suffixed with the rollout precision on
Megatron, e.g. one-step-a2_tis_s1234, fa4-a2_tis_s1234, mg-one-step-a2-fp8_tis_s1234,
mg-fa2-a2-spr4-fp8_tis_s1234. -spr<k> appears only for k > 1, -nogate only for a k = 1 fully-async run
with --submit-gate off, and -kv8 is appended for --kv-cache-dtype fp8_e4m3 (mg-fa4-a2-fp8-kv8_tis_s1234).
"""

from __future__ import annotations

import json
import os
import shlex
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import typer

from miles.true_on_policy import build_true_on_policy_launch_plan, get_megatron_model_type
from miles.utils.external_utils import command_utils

REPO_ROOT = Path(__file__).resolve().parents[1]

Level = Literal["strict", "sync", "one-step", "fully-async"]


@dataclass
class ScriptArgs(command_utils.ExecuteTrainConfig):
    level: Level = "sync"
    # fully-async only: the staleness bound N, in rollout batches (weight pushes). The launcher converts
    # it to miles' --max-weight-staleness, whose unit is the version number the trainer pushes: FSDP
    # bumps it once per push, Megatron once per optimizer step (megatron_utils/model.py,
    # bump_weight_version). So FSDP passes N and Megatron passes N * steps_per_rollout; with one step per
    # rollout the two agree.
    staleness: int = 2
    # optimizer steps per rollout batch (miles --num-steps-per-rollout): the 512 samples are split into k
    # mini-batches of 512 / k and each sample is used once. Same training compute as k = 1; the PPO
    # ratio is no longer 1 after the first mini-batch, so the 0.2/0.28 clip starts to act (intra-batch
    # off-policyness, on top of mismatch and staleness).
    steps_per_rollout: int = 1
    # fully-async only: gate submission on the staleness bound (--async-submit-within-staleness, AReaL).
    # auto = on when steps_per_rollout == 1. miles forbids it with more than one optimizer step per
    # rollout, so k > 1 runs bound staleness only by dropping stale groups. Pass off with k = 1 for the
    # matching control run (named ...-nogate).
    submit_gate: Literal["auto", "on", "off"] = "auto"
    # tis (the study's choice): decoupled PPO. The 0.2/0.28 clip is taken against the trainer's own
    #      recompute (r == 1 with one step per rollout); mismatch and staleness enter only through the
    #      detached weight clamp(pi_trainer / pi_rollout, 0, 2.0), the same for both signs of A.
    # rollout-logprobs (MRPD's choice, ablation only): the PPO ratio's denominator is the engine's
    #      log-prob, so the single-sided clip masks tokens by the sign of A. On sync this drives the
    #      rollout entropy up (README, "Why not rollout-logprobs").
    # none (ablation): ratio against the trainer's recompute, no weight.
    correction: Literal["rollout-logprobs", "tis", "none"] = "tis"

    num_gpus_per_node: int = 8
    # strict only: re-score the finished trajectory by SGLang prefill (miles' default true-on-policy plan).
    # Turn off once, as a diagnostic, to check the decode path itself is bitwise equal on multi-turn.
    strict_prefill_recompute: bool = True

    # async levels only: trainer GPUs; the rest serve rollout. 2 won the pilot (2 vs 4) and is the
    # default on both backends; override only if a re-pilot says otherwise. Report the split used.
    actor_gpus: int = 2

    # fsdp: the four on-policyness levels. megatron: the precision branch (bf16 / fp8 rollout).
    backend: Literal["fsdp", "megatron"] = "fsdp"
    rollout_precision: Literal["bf16", "fp8"] = "bf16"
    # SGLang KV cache dtype (--sglang-kv-cache-dtype). auto keeps BF16. fp8_e4m3 halves KV bytes and doubles
    # the cache's token capacity; on fa3 (head_dim 128) SGLang then also casts Q to FP8 and runs QK^T and PV
    # on FP8 tensor cores, with per-layer K/V scales of 1.0 (no calibrated scales in the checkpoint). The
    # trainer stays BF16, so this adds train/rollout mismatch on top of FP8 weights. Named ...-kv8.
    kv_cache_dtype: Literal["auto", "fp8_e4m3"] = "auto"
    # megatron only: BF16 trainer weights (torch_dist) and the FP8 copy SGLang serves for fp8 rollout;
    # both made by scripts/prepare_megatron.py
    ref_load: str = "/work/ckpt/Math_Qwen3-4B-Instruct-2507_SFT_torch_dist"
    fp8_checkpoint: str = "/work/ckpt/Math_Qwen3-4B-Instruct-2507_SFT-FP8"
    megatron_tp: int = 2  # as MRPD's Qwen3-4B preset and miles' Qwen3-4B FP8 recipe
    megatron_max_tokens_per_gpu: int = 16384  # with TP2 a whole 16k trajectory fits one micro-batch

    # /work is the host directory mounted into the container (see README)
    hf_checkpoint: str = "/work/ckpt/Math_Qwen3-4B-Instruct-2507_SFT"
    # The true-on-policy contract is looked up by the base model name, not the checkpoint path.
    model_name: str = "Qwen3-4B-Instruct-2507"
    prompt_data: str = "/work/data/math-train/train.jsonl"
    save_root: str = "/work/runs/onpolicyness"
    exp_name: str = ""

    # --- recipe (MRPD teacher_grpo_math.sh) ---
    # 0 -> 300 for every level (3 epochs). sync's wall-clock at 300 steps sets the budget T; async levels
    # usually reach step 300 before T and are not extended past it. The LR is constant, so this only
    # decides when a run stops.
    num_rollout: int = 0
    rollout_batch_size: int = 64
    n_samples_per_prompt: int = 8
    max_seq_len: int = 16384
    max_turns: int = 16
    max_tool_calls: int = 16
    temperature: float = 1.0
    lr: float = 1e-6
    eps_clip: float = 0.2
    eps_clip_high: float = 0.28
    seed: int = 1234

    # --- systems ---
    # FSDP micro-batch token cap (dynamic batching). 0 -> 32768 when colocated (optimizer state sharded 8
    # ways) and 16384 on the async trainer pool, where 2 GPUs hold half the 4B Adam state each and 32k
    # tokens of fp32 logits (152k vocab) run out of memory. 16384 still fits one whole trajectory. Only
    # how samples are packed into micro-batches changes, not the loss or the gradient.
    max_tokens_per_gpu: int = 0
    attn_implementation: str = "flash_attention_3"
    sglang_mem_fraction: float = 0.0  # 0 -> 0.7 colocated, 0.85 on a dedicated rollout pool
    sglang_server_concurrency: int = 0  # 0 -> miles default
    # 0 -> SGLang's default, as in miles' FSDP true-on-policy e2e test (MRPD's 4096 was for 40 GB cards)
    chunked_prefill_size: int = 0

    # --- outputs ---
    # FSDP checkpoint (model weights only) every N steps -> iter_N/{model,meta.json}; meta.json carries the
    # save timestamp used as wall-clock. Converted to HF and evaluated offline (scripts/eval_checkpoints.sh).
    save_interval: int = 20
    keep_optimizer: bool = False  # True makes runs resumable at ~4x the checkpoint size
    dump_rollouts: bool = False  # per-step rollout dumps for per-turn mismatch/staleness analysis (large)
    wandb_project: str = "onpolicyness-retool"
    # on (default): log to W&B; credentials come from `wandb login` or WANDB_API_KEY and are never put
    # on the command line. off: no W&B.
    wandb: Literal["on", "off"] = "on"
    extra_args: str = ""
    dry_run: bool = False  # print the resolved train command and exit
    # run miles' full argument parsing and validation in this process (no Ray, no GPUs) and exit
    check_args: bool = False

    run_id: str = field(default_factory=command_utils.create_run_id)

    def __post_init__(self):
        if self.backend == "megatron":
            assert self.level != "strict", "strict (true on-policy) needs --backend fsdp in this miles"
        if self.rollout_precision == "fp8":
            assert self.backend == "megatron", "fp8 rollout needs --backend megatron (FSDP cannot quantize at sync)"
        if self.kv_cache_dtype != "auto":
            assert self.level != "strict", "strict needs a BF16 KV cache (bitwise train/rollout equality)"
        is_async = self.level in ("one-step", "fully-async")
        if not self.num_rollout:
            self.num_rollout = 300
        if not self.max_tokens_per_gpu:
            self.max_tokens_per_gpu = 16384 if is_async else 32768
        samples = self.rollout_batch_size * self.n_samples_per_prompt
        assert self.steps_per_rollout >= 1 and samples % self.steps_per_rollout == 0, (
            f"--steps-per-rollout {self.steps_per_rollout} must divide the {samples} samples of a rollout"
        )
        if self.submit_gate == "auto":
            self.submit_gate = "on" if self.steps_per_rollout == 1 else "off"
        assert not (self.submit_gate == "on" and self.steps_per_rollout > 1), (
            "miles' --async-submit-within-staleness needs one optimizer step per rollout; use --submit-gate off"
        )
        if not self.exp_name:
            # fully-async is short-named fa<N> (N = --staleness): fa4-a2_tis_s1234
            tag = f"fa{self.staleness}" if self.level == "fully-async" else self.level
            if is_async:
                # the trainer/rollout split is part of the configuration: pilots at different splits must
                # not share a directory (--load would resume one from the other's checkpoint)
                tag = f"{tag}-a{self.actor_gpus}"
            if self.steps_per_rollout > 1:
                tag = f"{tag}-spr{self.steps_per_rollout}"  # e.g. mg-fa4-a2-spr4-fp8_tis_s1234
            elif self.level == "fully-async" and self.submit_gate == "off":
                tag = f"{tag}-nogate"
            if self.backend == "megatron":
                # e.g. mg-sync-fp8_tis_s1234; FSDP names stay as they were
                tag = f"mg-{tag}-{self.rollout_precision}"
            if self.kv_cache_dtype == "fp8_e4m3":
                tag = f"{tag}-kv8"  # e.g. mg-fa4-a2-fp8-kv8_tis_s1234
            self.exp_name = f"{tag}_{self.correction}_s{self.seed}"
        if is_async:
            assert 0 < self.actor_gpus < self.num_gpus_per_node, "actor_gpus must leave GPUs for rollout"
            if self.backend == "megatron":
                assert self.actor_gpus % self.megatron_tp == 0, (
                    f"--actor-gpus {self.actor_gpus} must be a multiple of the Megatron TP size {self.megatron_tp}"
                )
        if self.level == "fully-async":
            assert self.staleness >= 1, "use --level sync for staleness 0"


def _flags(**kwargs) -> str:
    out = []
    for key, value in kwargs.items():
        flag = "--" + key.replace("_", "-")
        if value is True:
            out.append(flag)
        elif value is False or value is None:
            continue
        else:
            out.append(f"{flag} {shlex.quote(str(value))}")
    return " ".join(out) + " "


def build_train_args(args: ScriptArgs) -> tuple[str, dict[str, str], str]:
    save_dir = f"{args.save_root}/{args.exp_name}"
    colocated = args.level in ("strict", "sync")

    megatron = args.backend == "megatron"
    ckpt = _flags(
        # what SGLang serves (and, on FSDP, what the trainer starts from); fp8 rollout serves the FP8 copy
        hf_checkpoint=args.fp8_checkpoint if args.rollout_precision == "fp8" else args.hf_checkpoint,
        # Megatron starts from the BF16 torch_dist weights when --load holds no checkpoint yet
        ref_load=args.ref_load if megatron else None,
        save=save_dir,
        load=save_dir,  # resume in place if the run is restarted
        save_interval=args.save_interval,
        no_save_optim=not args.keep_optimizer,
        # Megatron: a BF16 HF export at every save, evaluated as-is (its .complete marker is the
        # wall-clock stamp). FSDP saves iter_N/{model,meta.json}, converted at eval time.
        save_hf=f"{save_dir}/hf/rollout_{{rollout_id:07d}}" if megatron else None,
    )

    rollout = _flags(
        prompt_data=args.prompt_data,
        input_key="prompt",
        label_key="label",
        rollout_shuffle=True,
        rollout_seed=args.seed,
        num_rollout=args.num_rollout,
        rollout_batch_size=args.rollout_batch_size,
        n_samples_per_prompt=args.n_samples_per_prompt,
        # k = 1 (default): one optimizer step per rollout, so the PPO ratio starts at 1 and any distance
        # between behaviour and target policy comes only from mismatch (sync) or staleness (async).
        # k > 1: k mini-batches of 512 / k, which adds intra-batch off-policyness.
        global_batch_size=args.rollout_batch_size * args.n_samples_per_prompt // args.steps_per_rollout,
        num_steps_per_rollout=args.steps_per_rollout if args.steps_per_rollout > 1 else None,
        max_seq_len=args.max_seq_len,
        rollout_max_response_len=args.max_seq_len,
        rollout_temperature=args.temperature,
        balance_data=True,
        reward_key="score",
        custom_generate_function_path="retool_miles.generate_retool.generate",
        custom_rm_path="retool_miles.reward.reward_func",
        retool_max_turns=args.max_turns,
        retool_max_tool_calls=args.max_tool_calls,
    )
    if args.dump_rollouts:
        rollout += _flags(save_debug_rollout_data=f"{save_dir}/rollouts/rollout_{{rollout_id}}.pt")

    algo = _flags(
        advantage_estimator="grpo",
        entropy_coef=0.0,
        eps_clip=args.eps_clip,
        eps_clip_high=args.eps_clip_high,
        # No --get-mismatch-metrics: miles requires --custom-tis-function-path with it. Without it miles
        # still logs train_rollout_logprob_abs_diff and the rollout->train KL whenever rollout log-probs
        # exist, and --use-tis logs its own tis / tis_clipfrac / tis_abs.
        use_tis=args.correction == "tis",
        tis_clip=2.0 if args.correction == "tis" else None,
        use_rollout_logprobs=args.correction == "rollout-logprobs",
    )

    optim = _flags(
        optimizer="adam",
        lr=args.lr,
        lr_decay_style="constant",
        weight_decay=0.1,
        adam_beta1=0.9,
        adam_beta2=0.98,
    )

    mem = args.sglang_mem_fraction or (0.7 if colocated else 0.85)
    sglang = _flags(
        rollout_num_gpus_per_engine=1,
        sglang_mem_fraction_static=mem,
        # same attention kernel family in every level (strict requires fa3)
        sglang_attention_backend="fa3",
        sglang_chunked_prefill_size=args.chunked_prefill_size or None,
        sglang_server_concurrency=args.sglang_server_concurrency or None,
        sglang_kv_cache_dtype=None if args.kv_cache_dtype == "auto" else args.kv_cache_dtype,
    )

    if megatron:
        # MRPD's Qwen3-4B preset / miles' run-qwen3-4b-fp8.sh, with the trainer forward in BF16 either way
        backend = _flags(
            train_backend="megatron",
            tensor_model_parallel_size=args.megatron_tp,
            sequence_parallel=args.megatron_tp > 1,
            pipeline_model_parallel_size=1,
            context_parallel_size=1,
            expert_model_parallel_size=1,
            expert_tensor_parallel_size=1,
            recompute_granularity="full",
            recompute_method="uniform",
            recompute_num_layers=1,
            use_dynamic_batch_size=True,
            max_tokens_per_gpu=args.megatron_max_tokens_per_gpu,
            attention_dropout=0.0,
            hidden_dropout=0.0,
            accumulate_allreduce_grads_in_fp32=True,
            attention_softmax_in_fp32=True,
            attention_backend="flash",
            update_weight_buffer_size=512 * 1024 * 1024,
            # Same metrics and pi_old pipeline as FSDP. FSDP always runs the actor's forward-only pass and logs
            # rollout/entropy and rollout/log_probs from it. Megatron auto-skips that pass when one optimizer
            # step per rollout makes it redundant, which drops both metrics; entropy is the study's drift
            # diagnostic. --use-rollout-entropy only adds entropy to that pass (no loss uses it) and keeps the
            # pass on. Measured cost on FSDP: ~10 s of a ~390 s step.
            use_rollout_entropy=True,
        )
    else:
        backend = _flags(
            train_backend="fsdp",
            attn_implementation=args.attn_implementation,
            gradient_checkpointing=True,
            use_dynamic_batch_size=True,
            max_tokens_per_gpu=args.max_tokens_per_gpu,
            update_weight_buffer_size=512 * 1024 * 1024,
        )

    if colocated:
        placement = _flags(
            colocate=True,
            actor_num_nodes=1,
            actor_num_gpus_per_node=args.num_gpus_per_node,
            num_gpus_per_node=args.num_gpus_per_node,
        )
        train_script = "train.py"
    else:
        placement = _flags(
            actor_num_nodes=1,
            actor_num_gpus_per_node=args.actor_gpus,
            rollout_num_gpus=args.num_gpus_per_node - args.actor_gpus,
            num_gpus_per_node=args.num_gpus_per_node,
        )
        train_script = "train_async.py"
    if args.level == "fully-async":
        placement += _flags(
            fully_async=True,
            update_weights_interval=1,
            # --staleness is in rollout batches; Megatron's version counts optimizer steps (see ScriptArgs)
            max_weight_staleness=args.staleness * (args.steps_per_rollout if megatron else 1),
            async_submit_within_staleness=args.submit_gate == "on",
            pause_generation_mode="retract",
        )

    env: dict[str, str] = {
        "RETOOL_SANDBOX_CONCURRENCY": os.environ.get("RETOOL_SANDBOX_CONCURRENCY", "128"),
        # Mooncake ships two copies of a Go-built libetcd_wrapper.so (mooncake/ and the wheel's .libs/).
        # Importing mooncake loads a Go runtime into every Ray worker even though this study never uses
        # Mooncake (object store = ray, no output store). Its idle GC crashed the RolloutExecutor of
        # fa8/fa16 on a corrupted goroutine stack ("fatal error: unknown caller pc" / SIGSEGV in
        # runtime.scanstack). GOGC=off stops that GC, including the forced GC every 2 minutes, so the
        # idle runtime never scans its stacks. GOMEMLIMIT still lets Go programs that do allocate, such
        # as wandb-core, collect when they near 2 GiB. Neither touches the training math.
        "GOGC": "off",
        "GOMEMLIMIT": "2GiB",
    }
    strict = ""
    if args.level == "strict":
        plan = build_true_on_policy_launch_plan(
            _PlanArgs(model_name=args.model_name, rollout_num_gpus_per_engine=1)
        )
        strict = plan.train_args
        if not args.strict_prefill_recompute:
            # Diagnostic: keep the decode-path log-probs, to check that decode == prefill bitwise on
            # multi-turn trajectories (train/train_rollout_logprob_abs_diff must still be exactly 0).
            strict = strict.replace("--recompute-logprobs-via-prefill", "")
        env.update(plan.env_vars)

    misc = _flags(
        log_multi_turn=True,
        seed=args.seed,
        # decode-vs-prefill log-prob check (active only when the prefill recompute is on, i.e. strict)
        custom_rollout_log_function_path="retool_miles.metrics.log_rollout_data",
    )
    wandb = ""
    # On unless --wandb off. The local credential check only informs: where wandb keeps credentials
    # and which host it defaults to change between versions, and a run that silently logs nothing is
    # worse than one that fails at wandb.init() with "API key not configured".
    found, reason = _wandb_status()
    enabled = args.wandb == "on"
    if enabled:
        print(f"[run_retool] W&B ENABLED (credential check: {reason})", flush=True)
        if not found:
            print(
                "[run_retool] WARNING: no W&B credentials found locally; if the job fails at wandb.init, "
                "run `wandb login` in this container, or pass --wandb off",
                flush=True,
            )
    else:
        print("[run_retool] W&B DISABLED (--wandb off)", flush=True)
    if enabled and (base := _wandb_base_url()):
        # self-hosted server: make sure the job's workers talk to it (the URL is not a secret)
        env["WANDB_BASE_URL"] = base
    if enabled:
        # No --wandb-key: miles would print it in the job command and logs. wandb.init() finds the
        # credentials itself (`wandb login` -> ~/.netrc, which Ray workers on this node read too).
        wandb = _flags(
            use_wandb=True,
            wandb_project=args.wandb_project,
            wandb_group=args.exp_name,
            disable_wandb_random_suffix=True,
        )

    # strict's plan comes after the shared flags so its kernel choices win where they overlap.
    train_args = ckpt + rollout + algo + optim + sglang + backend + placement + misc + wandb + strict + args.extra_args
    return train_args, env, train_script


def _sglang_arg(parsed, name: str):
    """An SGLang server arg as miles resolved it. AllConfig keeps them in parsed.sglang.base_args, not as
    top-level sglang_* attributes; report rather than fail if that layout changes."""
    try:
        return parsed.sglang.base_args[name]
    except Exception as e:  # noqa: BLE001 - diagnostics only
        return f"<unreadable: {type(e).__name__}>"


def _check_args(train_args: str, train_script: str, megatron_model_type: str | None = None) -> None:
    """What the Ray job does first, without Ray: parse and validate the full command.

    Our hooks (generate / reward / rollout log) must import here for their flags to register; an import
    failure shows up as "unrecognized arguments: --retool-max-turns ...". On Megatron the model
    architecture flags are prepended exactly as miles' launcher does.
    """
    import sys

    from miles.utils.arguments import parse_args
    from miles.utils.external_utils.model_args_utils import load_model_args

    sys.path.insert(0, str(REPO_ROOT))
    if megatron_model_type:
        import torch

        # miles' launcher sets this for every Megatron job (command_utils.train_env_vars); TP > 1 requires it
        os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "1")

        if not torch.cuda.is_available():
            # Megatron's validate_args asks the GPU architecture when TP > 1. Off-GPU (a laptop), answer
            # as an H100 (sm90) so the rest of the validation still runs; on the cluster this is skipped.
            from megatron.training.utils import common_utils

            common_utils.get_device_arch_version = lambda: 9
            import megatron.training.arguments as megatron_arguments

            if hasattr(megatron_arguments, "get_device_arch_version"):
                megatron_arguments.get_device_arch_version = lambda: 9
    model_args = shlex.split(load_model_args(megatron_model_type)) if megatron_model_type else []
    sys.argv = [train_script, *model_args, *shlex.split(train_args)]
    parsed = parse_args()
    # hook flags live in the hook's own config; miles merges it into the rollout's args view at run time
    retool = parsed.custom_generate_function_path.config
    print(
        f"OK: {train_script} global_batch_size={parsed.global_batch_size} colocate={parsed.colocate} "
        f"fully_async={parsed.fully_async} max_weight_staleness={parsed.max_weight_staleness} "
        f"num_steps_per_rollout={parsed.num_steps_per_rollout} "
        f"async_submit_within_staleness={parsed.async_submit_within_staleness} "
        f"use_tis={parsed.use_tis} use_rollout_logprobs={parsed.use_rollout_logprobs} "
        f"true_on_policy_mode={parsed.true_on_policy_mode} "
        f"recompute_logprobs_via_prefill={parsed.recompute_logprobs_via_prefill} "
        f"retool_max_turns={retool.retool_max_turns} retool_max_tool_calls={retool.retool_max_tool_calls} "
        f"max_seq_len={parsed.max_seq_len} train_backend={parsed.train_backend} "
        f"sglang_kv_cache_dtype={_sglang_arg(parsed, 'kv_cache_dtype')} "
        f"sglang_attention_backend={_sglang_arg(parsed, 'attention_backend')} "
        f"hf_checkpoint={parsed.hf_checkpoint} save_hf={parsed.save_hf}"
    )


def _wandb_base_url() -> str | None:
    """The W&B server: WANDB_BASE_URL, else what `wandb login --host ...` stored, else None (wandb.ai)."""
    if url := os.environ.get("WANDB_BASE_URL"):
        return url
    settings = Path(os.environ.get("WANDB_CONFIG_DIR", Path.home() / ".config" / "wandb")) / "settings"
    try:
        for line in settings.read_text().splitlines():
            key, _, value = line.partition("=")
            if key.strip() == "base_url" and value.strip():
                return value.strip()
    except OSError:
        pass
    return None


def _wandb_status() -> tuple[bool, str]:
    """Whether W&B credentials exist, and why. Works for wandb.ai and self-hosted servers."""
    if os.environ.get("WANDB_API_KEY"):
        return True, "WANDB_API_KEY is set"
    netrc = Path(os.environ.get("NETRC", Path.home() / ".netrc"))
    try:
        text = netrc.read_text()
    except OSError:
        return False, f"no WANDB_API_KEY and no {netrc}; run `wandb login` (add --host for a self-hosted server)"
    hosts = [tok for line in text.splitlines() if (parts := line.split()) and parts[0] == "machine" for tok in parts[1:2]]
    base = _wandb_base_url()
    base_host = base.split("://", 1)[-1].split("/", 1)[0] if base else None
    for host in hosts:
        # W&B's public cloud is api.forge.coreweave.com since wandb 0.3x (formerly api.wandb.ai)
        if "wandb" in host or "forge.coreweave.com" in host or host == base_host:
            return True, f"~/.netrc has credentials for {host}"
    return False, f"{netrc} has no W&B entry (hosts: {hosts or 'none'}); run `wandb login` (add --host if self-hosted)"


@dataclass
class _PlanArgs:
    model_name: str
    rollout_num_gpus_per_engine: int
    true_on_policy: bool = True
    train_backend: str = "fsdp"
    tensor_model_parallel_size: int = 1
    context_parallel_size: int = 1
    pipeline_model_parallel_size: int = 1
    true_on_policy_contract: str | None = None


def _write_run_meta(args: ScriptArgs, train_args: str, train_script: str) -> None:
    """Launch time and config, read by scripts/collect_wallclock.py. The key is masked."""
    save_dir = Path(args.save_root) / args.exp_name
    save_dir.mkdir(parents=True, exist_ok=True)
    meta_path = save_dir / "run_meta.json"
    launches = json.loads(meta_path.read_text())["launches"] if meta_path.exists() else []
    masked = train_args
    if key := os.environ.get("WANDB_API_KEY"):
        masked = masked.replace(key, "***")
    launches.append({"launch_time": time.time(), "train_script": train_script, "train_args": masked})
    meta_path.write_text(
        json.dumps({"exp_name": args.exp_name, "script_args": asdict(args), "launches": launches}, indent=2, default=str)
    )


@command_utils.dataclass_cli
def main(args: ScriptArgs):
    train_args, env, train_script = build_train_args(args)
    # Megatron needs the architecture flags; miles' launcher splices them in from this model type
    megatron_model_type = get_megatron_model_type(args.model_name) if args.backend == "megatron" else None
    if args.backend == "megatron" and not args.dry_run:
        # /work is per node: a node that never ran prepare_megatron.py has neither checkpoint, and HF then
        # misreads the missing FP8 path as a Hub repo id ("Repo id must be in the form ...").
        needed = [Path(args.ref_load) / "latest_checkpointed_iteration.txt"]
        if args.rollout_precision == "fp8":
            needed.append(Path(args.fp8_checkpoint) / "config.json")
        if missing := [str(p) for p in needed if not p.exists()]:
            raise SystemExit(
                f"[run_retool] missing {', '.join(missing)}. Run `python scripts/prepare_megatron.py` once on "
                "this node (it converts the BF16 torch_dist and the FP8 copy, and skips what already exists)."
            )
    if args.dry_run:
        print(train_script, f"megatron_model_type={megatron_model_type}")
        print(json.dumps(env))
        print(train_args.replace(" --", " \\\n  --"))
        return
    if args.check_args:
        _check_args(train_args, train_script, megatron_model_type)
        return
    if args.rollout_precision == "fp8":
        # The image's SGLang casts activations to the FP8 weight dtype and crashes; see the module docstring.
        from patch_sglang_fp8 import patch, sglang_models_dir

        report = patch(sglang_models_dir())
        for line in report:
            print(f"[patch_sglang_fp8] {line}")
        if any("pattern not found" in line for line in report):
            raise SystemExit(
                "[patch_sglang_fp8] this SGLang no longer has the cast the patch fixes. Check whether the image "
                "changed (the study pins radixark/miles:dev-202612180536) before launching an FP8 run."
            )
    _write_run_meta(args, train_args, train_script)
    U = args.create_backend()
    U.execute_train(
        train_args=train_args,
        num_gpus_per_node=args.num_gpus_per_node,
        megatron_model_type=megatron_model_type,
        train_script=train_script,
        extra_env_vars=env,
        extra_python_paths=(str(REPO_ROOT),),
    )


if __name__ == "__main__":
    typer.run(main)
