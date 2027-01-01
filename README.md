# On-policyness × long-horizon multi-turn RL (ReTool on miles)

How much does on-policyness matter for multi-turn tool-use RL (ReTool: up to 16 tool calls and 16k
tokens per trajectory) when the comparison is **fair in wall-clock time**? Everything runs on one
8×H100 node with the same recipe. Only the on-policyness level changes:

| Level | `--level` | Weights that generate rollout k | GPUs |
|---|---|---|---|
| (1) strict on-policy | `strict` | θ_k; trainer and engine log-probs bitwise equal | 8, colocated |
| (2) ordinary sync | `sync` | θ_k | 8, colocated |
| (3) staleness exactly 1 | `one-step` | θ_{k-1}, one version per trajectory | 2 train / 6 rollout |
| (4) staleness ≤ N | `fully-async --staleness N` | θ_{k-N..k-1}, may change mid-trajectory | 2 train / 6 rollout |

A second branch (`--backend megatron`) crosses BF16 vs FP8 rollout with sync vs one-step.

---

## Quick start

### 1. Host and container

You need one 8×H100 (80 GB) node per training run. The launcher runs `ray stop` and `pkill sglang`
first, so put **only one run on a node at a time**. Every container mounts one host directory as
`/work`; plan for several hundred GB per run.

```bash
export WORK=/data/onpolicyness && mkdir -p $WORK/{ckpt,data,runs}
docker pull radixark/miles:dev-202612180536          # pinned: built right after miles 8c1b4fc
docker run -it --gpus all --ipc=host --shm-size=32g \
  --ulimit memlock=-1 --ulimit stack=67108864 --network=host \
  -v $WORK:/work --name onpolicyness radixark/miles:dev-202612180536 /bin/bash
```

Inside the container, check that miles is at `8c1b4fc`. The install is editable, so a checkout is
enough:
```bash
git -C /root/miles log -1 --format='%h'
# if not: git -C /root/miles fetch --depth 1 origin 8c1b4fc5240216c9dcbf0dd02ab6291584a11c04 && git -C /root/miles checkout FETCH_HEAD
```
Then install the eval grader's packages (the image lacks them; `scripts/eval_checkpoints.sh` also
installs them itself if they are missing):
```bash
pip install math-verify latex2sympy2_extended pylatexenc
```

### 2. Code, checkpoint, data, W&B

```bash
git clone https://github.com/Yueeeeeeee/on-policyness.git /work/on-policyness
git clone https://github.com/Yueeeeeeee/MRPD /work/MRPD          # eval harness only
hf download baohao/Math_Qwen3-4B-Instruct-2507_SFT --local-dir /work/ckpt/Math_Qwen3-4B-Instruct-2507_SFT
hf download baohao/math-train --repo-type dataset --local-dir /work/data/math-train
wandb login      # stores the key in ~/.netrc; never pass it on the command line (miles logs the command)
```

### 3. Sanity checks (CPU only)

```bash
cd /work/on-policyness && mkdir -p /work/logs
QWEN3_TOKENIZER_DIR=/work/ckpt/Math_Qwen3-4B-Instruct-2507_SFT python -m pytest -q   # 80 passed
for lvl in strict sync one-step; do python scripts/run_retool.py --level $lvl --check-args; done
python scripts/run_retool.py --level fully-async --staleness 2 --check-args
```

`--check-args` runs miles' full argument validation without Ray or GPUs. `--dry-run` prints the
resolved command.

### 4. FSDP: the four levels

```bash
python scripts/run_retool.py --level strict                    2>&1 | tee /work/logs/strict_tis_s1234.log
python scripts/run_retool.py --level sync                      2>&1 | tee /work/logs/sync_tis_s1234.log
python scripts/run_retool.py --level one-step                  2>&1 | tee /work/logs/one-step-a2_tis_s1234.log
python scripts/run_retool.py --level fully-async --staleness 2 2>&1 | tee /work/logs/fa2-a2_tis_s1234.log  # also 4, 8 (fa4-a2_..., fa8-a2_...)
# more seeds: add --seed 1 / 2 / 3
```

For seed 1234 the strict run already exists as `strict_rollout-logprobs_s1234`. Under strict the
correction has no effect, so do not rerun it.

### 5. Megatron: BF16 / FP8 rollout × sync / one-step, FP8 fully-async, steps-per-rollout, FP8 KV cache

```bash
python scripts/prepare_megatron.py      # once per node (/work is per node): BF16 torch_dist for the trainer + block-wise FP8 copy for SGLang
for p in bf16 fp8; do for lvl in sync one-step; do
  python scripts/run_retool.py --backend megatron --level $lvl --rollout-precision $p --check-args
done; done

python scripts/run_retool.py --backend megatron --level sync     --rollout-precision bf16 2>&1 | tee /work/logs/mg-sync-bf16_tis_s1234.log
python scripts/run_retool.py --backend megatron --level sync     --rollout-precision fp8  2>&1 | tee /work/logs/mg-sync-fp8_tis_s1234.log
python scripts/run_retool.py --backend megatron --level one-step --rollout-precision bf16 2>&1 | tee /work/logs/mg-one-step-a2-bf16_tis_s1234.log
python scripts/run_retool.py --backend megatron --level one-step --rollout-precision fp8  2>&1 | tee /work/logs/mg-one-step-a2-fp8_tis_s1234.log

# FP8 fully-async: N (--staleness) is free to choose; the run is named mg-fa<N>-a2-fp8_tis_s1234
N=2
python scripts/run_retool.py --backend megatron --level fully-async --staleness $N --rollout-precision fp8 --check-args
python scripts/run_retool.py --backend megatron --level fully-async --staleness $N --rollout-precision fp8 2>&1 | tee /work/logs/mg-fa${N}-a2-fp8_tis_s1234.log
```

The fully-async run uses the same 2 trainer / 6 rollout split and the same FP8 weight sync as
`mg-one-step-a2-fp8`. It has no BF16 Megatron counterpart. Compare it within the Megatron branch,
against `mg-one-step-a2-fp8` and `mg-sync-fp8`. FSDP's `fa<N>-a2` at the same N is only a loose
reference, because the backend differs.

**Stacking off-policy effects: `--steps-per-rollout k`** (Megatron, any level). The 512 samples of a
rollout batch are split into k mini-batches of 512 / k, one optimizer step each, every sample used once
(miles `--num-steps-per-rollout`; not PPO multi-epoch). Mini-batch j is trained on a policy j steps
newer than the one that generated it, so the PPO clip becomes active (`pg_clipfrac` > 0). This adds to
the FP8 mismatch and the async staleness. Training compute per batch is unchanged.

```bash
K=4; N=2
python scripts/run_retool.py --backend megatron --level sync        --steps-per-rollout $K --rollout-precision fp8   # mg-sync-spr4-fp8_tis_s1234
python scripts/run_retool.py --backend megatron --level one-step    --steps-per-rollout $K --rollout-precision fp8   # mg-one-step-a2-spr4-fp8_tis_s1234
python scripts/run_retool.py --backend megatron --level fully-async --staleness $N --steps-per-rollout $K --rollout-precision fp8 --check-args
python scripts/run_retool.py --backend megatron --level fully-async --staleness $N --steps-per-rollout $K --rollout-precision fp8 2>&1 | tee /work/logs/mg-fa${N}-a2-spr${K}-fp8_tis_s1234.log
# k = 1 control for the fully-async run without the submission gate (see below): mg-fa2-a2-nogate-fp8_tis_s1234
python scripts/run_retool.py --backend megatron --level fully-async --staleness $N --submit-gate off --rollout-precision fp8
```

- **`--staleness N` is always in rollout batches.** miles counts weight versions differently per
  backend: FSDP bumps the version once per weight push, Megatron once per `optimizer.step()`. With
  k > 1 a Megatron batch is k versions, so the launcher passes `--max-weight-staleness N*k` (FSDP: N).
  `mg-fa2-a2-spr4` therefore allows the same 2 batches of lag as `mg-fa2-a2`, and the staleness under
  `rollout/fully_async/*` reads in optimizer steps (≤ N·k).
- **No submission gate with k > 1.** miles allows `--async-submit-within-staleness` only with one
  optimizer step per rollout, so the launcher drops it (`--submit-gate auto`: on iff k = 1). Staleness
  is then bounded only by dropping stale groups after generation, so more groups can be filtered than
  in the gated run. `--submit-gate off` with k = 1 (named `-nogate`) separates the gate's effect
  from k's.
- **300 steps still means 300 rollout batches** (3 epochs), i.e. 300·k optimizer steps. miles logs
  `train/*` at `train/step` = rollout·k + j, so compare runs against `rollout/step`, not `train/step`.
- π_old for the PPO ratio and the TIS weight is computed once per batch, before the first of the k
  steps, so r drifts away from 1 over the batch while w is defined as at k = 1.
- k must divide 512. At k = 1 names and flags are unchanged, so existing runs resume in place.

**FP8 KV cache: `--kv-cache-dtype fp8_e4m3`** (named `-kv8`). The FP8 rollout above keeps a BF16 KV
cache (see [FP8 notes](#fp8-notes)). Decode is bound by reading that cache, so FP8 KV should give a
much larger rollout speed-up than FP8 weights did. It also adds train/rollout mismatch. Each run below
is compared with the same command without the flag (`mg-sync-fp8`, `mg-one-step-a2-fp8`,
`mg-fa2-a2-fp8`, `mg-fa4-a2-fp8`).

```bash
KV="--rollout-precision fp8 --kv-cache-dtype fp8_e4m3"
python scripts/run_retool.py --backend megatron --level sync $KV --check-args     # expect sglang_kv_cache_dtype=fp8_e4m3
python scripts/run_retool.py --backend megatron --level sync $KV 2>&1 | tee /work/logs/mg-sync-fp8-kv8_tis_s1234.log
python scripts/run_retool.py --backend megatron --level one-step $KV 2>&1 | tee /work/logs/mg-one-step-a2-fp8-kv8_tis_s1234.log
python scripts/run_retool.py --backend megatron --level fully-async --staleness 2 $KV 2>&1 | tee /work/logs/mg-fa2-a2-fp8-kv8_tis_s1234.log
python scripts/run_retool.py --backend megatron --level fully-async --staleness 4 $KV 2>&1 | tee /work/logs/mg-fa4-a2-fp8-kv8_tis_s1234.log
```

- **Confirm it took effect** in the first SGLang lines. They should read
  `KV Cache is allocated. dtype: torch.float8_e4m3fn` with about twice the BF16 `#tokens`: ≈716k per
  engine for sync (was 358k) and ≈909k for the others (was 455k).
- **What to compare over the first 20–30 steps:**
  - `perf/step_time`, `perf/rollout_time`, `perf/train_wait_time`;
  - retractions (`KV cache pool is full` in the log);
  - `rollout/prefix_cache_hit_rate`;
  - `train_rollout_logprob_abs_diff` and `rollout/entropy`.
- **What to expect, from the BF16-KV runs' decode logs:**
  - decode costs ≈0.05 ms per 1k cached tokens (≈2.9 TB/s, near H100 bandwidth);
  - FSDP fa4's engines sat above 90% KV usage about half the time.

  Rollout should therefore speed up ≈1.4–1.8×. sync and one-step should get ≈25–30% faster per step.
  Fully-async should become trainer-bound (Megatron fa4: ≈240 → ≈170 s/step, `train_wait_time` near 0),
  the first regime where N binds.
- k > 1 stacks as usual, e.g. `--staleness 4 --steps-per-rollout 2 $KV` → `mg-fa4-a2-spr2-fp8-kv8`.

FP8 needs no manual step. The launcher patches the image's SGLang before every FP8 launch; see
[FP8 notes](#fp8-notes).

### 6. Runs: names, failures, restarts

- Each run lives in `/work/runs/onpolicyness/<name>/`, for example `sync_tis_s1234`,
  `one-step-a2_tis_s1234` or `mg-sync-fp8_tis_s1234`.
- **Name format:** `[mg-]<level|fa<N>>[-a<actor_gpus>][-spr<k> | -nogate][-<precision>][-kv8]_<correction>_s<seed>`,
  e.g. `mg-fa4-a2-spr2-fp8-kv8_tis_s1234`.
  - `mg-` and `-<precision>` appear on Megatron only.
  - `-spr<k>` appears only for k > 1.
  - `-nogate` appears only for a k = 1 fully-async run with `--submit-gate off`.
  - `-kv8` appears only with `--kv-cache-dtype fp8_e4m3`.
- `--exp-name` overrides the name. Use it for ablations and sweeps, otherwise they share a directory
  with the default run.
- A checkpoint (weights only) is saved every 20 steps. Every level runs 300 steps (3 epochs). The
  async levels usually get there before the budget T and are not extended past step 300.
- **If a run fails**, the launcher's last lines are only a `CalledProcessError`. The real error is
  earlier in the log:
  ```bash
  grep -n -m 5 -E "Traceback|Error|error:" /work/logs/<name>.log
  ```
  A `RolloutExecutor` dying with Go frames (`fatal error: unknown caller pc`, or `SIGSEGV` in
  `runtime.scanstack`) was the idle Go runtime that Mooncake's `libetcd_wrapper.so` loads. It hit
  fa8 and fa16. The launcher now sets `GOGC=off GOMEMLIMIT=2GiB` for every worker, so a run started
  before that change needs `git pull` before it restarts.
- **Restarting.** The same command resumes from the latest checkpoint in the run's directory, with
  Adam reset unless the run used `--keep-optimizer`.
- **To start over**, for example after a code change that affects the run, delete the directory
  first. Otherwise the run silently resumes:
  ```bash
  cd /work/on-policyness && git pull
  rm -rf /work/runs/onpolicyness/<name>
  python scripts/run_retool.py ...      # same command as before
  ```

### 7. Evaluation (separate container, GPUs no training run uses)

`/work` is per node, so evaluate on each node the runs that node trained, once its GPUs are free (eval
uses all 8).

```bash
cd /work/on-policyness && git pull      # eval_checkpoints.sh pip-installs the grader's packages if missing
tmux new -s eval
MRPD_ROOT=/work/MRPD bash scripts/eval_all.sh                        # every run in /work/runs/onpolicyness
EVAL_STEPS="100 200 300" MRPD_ROOT=/work/MRPD bash scripts/eval_all.sh  # cheaper first pass: only these steps
EVAL_HOURS="10 15 20" MRPD_ROOT=/work/MRPD bash scripts/eval_all.sh     # per run, the checkpoint at each wall-clock budget
MRPD_ROOT=/work/MRPD bash scripts/eval_all.sh /work/runs/onpolicyness/mg-*kv8*   # only some runs
```

- **Results.** One `summary.json` per checkpoint and set, `<run>/eval/iter_<step>/hf/<set>/summary.json`
  (per-sample traces in `results.jsonl` beside it).
- **All metrics in one file.** At the end, `eval_all.sh` collects every run into
  `/work/runs/onpolicyness/eval_results.{json,csv,png}`. Each row has:
  - run, level, staleness, backend, precision, kv_cache_dtype, steps_per_rollout;
  - step, hours, per-set accuracy, the six-set mean, per-set timeout rates.
- **Rebuilding the table without evaluating:**
  `python scripts/collect_wallclock.py /work/runs/onpolicyness/*/ --json r.json --csv r.csv`.
- **Partly evaluated steps** (fewer than six sets) are left out of the table.
- **Per-run logs** are in `/work/runs/onpolicyness/_eval_logs/<run>.log`.
- **Stopping and continuing.** Ctrl-C in the tmux window (or a reboot), then rerun the same command.
  - Finished steps are skipped.
  - In an interrupted step, MRPD's `--resume` keeps the finished prompts and reruns the ones that were
    in flight.
  - A set whose summary has a timeout rate above `MAX_TIMEOUT_RATE` (default 0.05) is evaluated again.
    This happens, for example, when the server died under it.
  - An FSDP conversion that was killed is redone, never served half-written.
  - Do not stop it with `kill <pid>` of the script alone: that leaves `eval.py` running. The next start
    refuses to run while an SGLang server answers on port 30000 or an `eval.py` is alive, and says what
    to stop.
- **Running while training continues.** Only finished checkpoints are evaluated; the rest are picked up
  on the next rerun.
- **Throughput.** SGLang runs as TP 1 × DP 8. `eval_checkpoints.sh` raises MRPD's `MAX_CONCURRENT`
  from 128 to 384 samples in flight, i.e. 48 per GPU, which uses about 250k of the ~350k KV tokens per
  GPU. `TOOL_SANDBOX_CONCURRENCY` is raised to match.
  - Both can be overridden by environment variable.
  - `MAX_RUNNING_REQUESTS` (128) is per GPU and does not bind.
  - Concurrency only changes speed, not what is scored. A sample's 1200 s timeout starts when it gets a
    slot.
- HF copies are deleted afterwards unless `KEEP_HF=1`.
- For the SFT baseline (expect ≈ 47.3 six-set mean), run:
  `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 EVAL_OUTPUT_ROOT=/work/runs/sft_eval bash /work/MRPD/scripts/eval/math.sh /work/ckpt/Math_Qwen3-4B-Instruct-2507_SFT`.
  Keep the thread limits: without them the sandbox's memory cap turns sympy calls into `MemoryError`.

### 8. What to check on the first steps (W&B project `onpolicyness-retool`)

| Run | Expect |
|---|---|
| every run with k = 1 | `pg_clipfrac` = `ppo_kl` = 0 (one optimizer step per rollout); `tis_clipfrac` near 0 |
| `*-spr<k>` | `pg_clipfrac`, `ppo_kl` > 0, growing with k |
| `strict` | `train_rollout_logprob_abs_diff` and `rollout/decode_prefill/abs_diff_max` exactly 0 |
| `sync` | `train_rollout_logprob_abs_diff` small and non-zero (~0.008–0.01) |
| `one-step` | weight-version lag exactly 1 (Megatron `-spr<k>`: exactly k) |
| `fully-async` | staleness under `rollout/fully_async/*` ≤ N (Megatron `-spr<k>`: ≤ N·k optimizer steps) |
| `mg-*-fp8` | `train_rollout_logprob_abs_diff` ~5× the BF16 run's (≈0.04 vs 0.008) and flat |
| `*-kv8` | SGLang log `KV Cache is allocated. dtype: torch.float8_e4m3fn`, ~2× `#tokens`; `abs_diff` above the FP8 run's ≈0.039 and flat |
| every run | `rollout/entropy` ≈ 0.12 and flat; a steady rise is the drift described below |

If the SGLang logs show frequent KV retraction at 16k context, cap in-flight requests with
`--sglang-server-concurrency`.

---

## Reference

### Recipe

MRPD's ReTool math expert, starting from `baohao/Math_Qwen3-4B-Instruct-2507_SFT` and trained on
`baohao/math-train` (6400 problems):
- GRPO with 64 prompts × 8 samples, lr 1e-6 constant, temperature 1, no KL or entropy term.
- 16 turns / 16 tool calls, 16384 tokens per trajectory.
- **One optimizer step per rollout** in every main-table run. Any distance between the behaviour and
  target policies therefore comes only from train/inference mismatch or staleness, never from
  multi-epoch PPO drift. The Megatron `-spr<k>` runs add intra-batch drift on purpose (section 5).

### Off-policy correction: `--correction tis` (default, all levels)

PPO clip 0.2 / 0.28 plus truncated importance sampling at 2.0. This is the decoupled form of
https://fengyao.notion.site/off-policy-rl, the same as slime's `--use-tis` and verl's
`decoupled_token_is(2.0)`. Per token:
- r = π_θ / π_trainer(θ_old), clipped at 0.2 / 0.28.
- w = clamp(π_trainer(θ_old) / π_rollout, 0, 2), detached, multiplied onto the clipped loss.

With one step per rollout (k = 1, all main runs) r ≡ 1, so mismatch and staleness enter only through w, symmetrically in
the sign of the advantage. π_trainer(θ_old) comes from the actor's forward-only pass. FSDP always runs
that pass. On Megatron the launcher keeps it with `--use-rollout-entropy`, which also logs
`rollout/entropy`.

**Why not `rollout-logprobs`** (MRPD's choice, and this study's original one). It puts the engine's
log-probs in the ratio, so mismatch hits the single-sided clip and masks tokens by the sign of A:
- A<0 tokens with ρ<0.8 get no gradient;
- A>0 tokens with ρ>1.28 get no gradient.

Since sampled tokens tend to have ρ<1, entropy drifts up. Seed 1234, 25-step means:

| sync run | entropy, step 0 → 150 → 275 | reward at 275 |
|---|---|---|
| `strict_rollout-logprobs_s1234` (r ≡ w ≡ 1) | 0.118 → 0.116 → 0.122 | 0.32 |
| `sync_rollout-logprobs_s1234` | 0.119 → 0.255 → 0.493 | 0.20 |
| `sync_tis_s1234` | 0.118 → 0.118 → 0.127 | 0.33 |
| `sync_none_s1234` (no weight) | 0.118 → 0.121 → 0.123 | 0.28 |
| `sync_symmask_s1234` (IcePop [0.8, 1.28], both signs) | 0.121 → 0.104 → 0.097 (step 200) | — |

The table points to three patterns. Masking only the A<0 tail raises entropy, masking both signs
lowers it, and masking neither keeps it flat. These runs form a correction ablation, separate from
the four-level comparison. To reproduce them:
```bash
python scripts/run_retool.py --level sync --correction rollout-logprobs
python scripts/run_retool.py --level sync --correction none
python scripts/run_retool.py --level sync --correction none --exp-name sync_symmask_s1234 \
  --extra-args "--get-mismatch-metrics --custom-tis-function-path miles.backends.training_utils.loss.hub.corrections.icepop_function --tis-clip-low 0.8 --tis-clip 1.28"
```

### Wall-clock-fair protocol

- **Held fixed:** the node, the recipe, the correction, TP=1 rollout engines, and SGLang with fa3. The
  Megatron branch is compared only within itself.
- **What varies is what is being compared.** `strict` pays for deterministic kernels and prefill
  re-scoring. The async levels split the node, because `train_async.py` cannot colocate FSDP.
- **The split is a knob that sync does not have.** It was tuned with a ~10-step pilot of 2 vs 4 trainer
  GPUs; 2 was faster.
  - The runs are rollout-bound. On Megatron, 2-GPU training is ~80 s against a ~220 s rollout.
  - Megatron's TP=2 needs an even split.
  - A single GPU cannot hold 4B with Adam at 16k tokens.
  - So `--actor-gpus 2` is the default for every async run, on both backends. Count pilot GPU-hours as
    tuning cost.
- **Wall-clock** at step N is the checkpoint save time minus the launch time, with the downtime
  between restarts removed. It includes startup and saves and excludes eval. The save time is
  `iter_N/meta.json` on FSDP and `hf/rollout_<N-1>/.complete` on Megatron.
- **Reporting:**
  - Plot accuracy vs. hours (main) and vs. steps.
  - Report the best accuracy within budget T, which is `sync`'s time for 300 steps; on Megatron it is
    `mg-sync-bf16`'s. A run that reaches step 300 before T is compared on its 300 steps.
  - Report the time to reach `sync`'s step-300 accuracy.
  - Run ≥ 2–3 seeds per level.

### Evaluation data

MRPD's six sets, scored as mean pass@1 with the training settings (temperature 1, 16k tokens, 16
turns):

| Set | Problems | Samples per problem | Near-duplicates of training |
|---|---|---|---|
| aime24 / aime25 | 30 / 30 | 8 | 0 / 0 |
| amc23 | 40 | 8 | 4 |
| minerva_math | 272 | 4 | 0 |
| olympiadbench | 675 | 4 | 9 |
| math500 | 500 | 4 | 4 |

- The headline metric is the six-set mean, because AIME alone is noisy.
- Timed-out samples (1200 s cap) are dropped. `collect_wallclock.py` warns above a 1% timeout rate.
- The near-duplicates affect every level equally. Report a version without them next to absolute
  numbers.

### FP8 notes

- **How FP8 rollout works.** SGLang serves a block-wise FP8 copy of the SFT checkpoint (e4m3, 128×128
  blocks), while the trainer stays BF16. Every weight sync re-quantizes into the same blocks. FP8 is
  Megatron-only: miles' FSDP rejects FP8 checkpoints.
  - FP8 covers the weights and the input of every linear layer, which is quantized per token in groups of
    128 just before the FP8 GEMM.
  - Norms, RoPE, attention, the residual stream, lm_head and sampling stay BF16 or FP32.
  - So does the KV cache (`KV Cache is allocated. dtype: torch.bfloat16`). The memory the FP8 weights
    free only adds ≈6–8% KV capacity.
- **FP8 KV cache (`--kv-cache-dtype fp8_e4m3`, opt-in).** SGLang `c6fbfaf2` maps it to
  `torch.float8_e4m3fn`. It needs no checkpoint change.
  - With fa3 and head_dim 128, `prepare_paged_mha_query` also casts Q to FP8. QKᵀ and PV run on FP8
    tensor cores, softmax in FP32.
  - K/V scales are 1.0, because the checkpoint carries no calibrated scales. Qwen3's QK-norm keeps q and
    k in range.
  - This is FP8 attention, not only FP8 storage, and the trainer stays BF16.
  - Strict rejects it. `patch_sglang_fp8.py` does not touch the KV path.
  - If the mismatch is too large, try storage-only FP8 KV, where Q stays BF16 and K/V are dequantized in
    the kernel. Add `--extra-args "--sglang-attention-backend flashinfer" --exp-name <name>-flashinfer`;
    the later flag wins.
- **SGLang patch (automatic).** The image's SGLang crashes on block-FP8 Qwen3 with
  `assert in_dtype in _SUPPORTED_INPUT_DTYPES`. Qwen's own FP8 checkpoint crashes too, as does
  `dev-202612232259`.
  - The cause: sglang-miles' true-on-policy patch (`0feda416`) casts the activation to the projection's
    `weight.dtype`, which is fp8.
  - `scripts/patch_sglang_fp8.py` casts to `params_dtype` instead. That is a no-op for BF16 layers.
  - `run_retool.py` applies it before every FP8 launch and logs `[patch_sglang_fp8] ...`.
  - If the SGLang source has changed and the patch no longer applies, the launcher stops before
    starting Ray.
- **Weight sync was verified once** (W&B `csq6o6k5`) with miles' `--check-weight-update-equal`.
  - Every tensor reached the engines.
  - All tensors matched the offline FP8 copy up to one-ulp rounding (`num_exceed=0`,
    `mean_abs_err` ~1e-13).
  - That check is bitwise, so it reports `check tensor equality failed` even when the sync is correct.
  - To repeat it, run with `--num-rollout 1 --exp-name wcheck-fp8 --extra-args "--check-weight-update-equal"`
    and expect only `num_exceed=0` in the log.
- **Eval.** Every arm is evaluated the same way: BF16 weights, BF16 KV cache, SGLang's default
  attention backend. FP8 and `-kv8` arms are therefore scored as the BF16 policies they trained, and
  the comparison does not mix in quantization error at test time.
  - **Megatron's `--save-hf` export cannot be used for FP8-rollout runs.** It goes through a
    Megatron-Bridge built from the FP8 copy, so it writes block-wise FP8 weights with `*_scale_inv` and
    the FP8 config. For example, `mg-fa2-a2-fp8` step 300 has 252 `F8_E4M3` linear weights, 252 scales,
    and 146 BF16 tensors.
  - **`eval_checkpoints.sh` therefore converts the torch_dist checkpoint of the same step instead.**
    - miles names Megatron checkpoints by rollout id, so step 300 is `<run>/iter_0000299`, whatever
      `--steps-per-rollout` is. FSDP names the same step `iter_0000300`.
    - The checkpoint holds the trainer's BF16 weights as `__*_0.distcp`, `.metadata` and `metadata.json`.
      There is no `common.pt`, which miles' `convert_torch_dist_to_hf.py` needs.
    - `scripts/convert_megatron_to_hf.py` reads the model tensors with `torch.distributed.checkpoint`. It
      maps them with miles' Qwen2/Qwen3 rules, taking sizes from the SFT `config.json`, and drops the
      vocab padding.
    - It then compares the result with the export of the same step. Tensors the export holds in BF16 must
      be equal. FP8 tensors, dequantized with their `*_scale_inv`, must be within FP8 rounding (relative
      error < 0.08). A mapping error would be off by O(1), so this catches it before anything is served.
  - **The export is served only when a step has no torch_dist checkpoint, and only if it is plain BF16**
    (BF16-rollout runs). The BF16 SFT config then replaces the copied one.
  - **`scripts/check_hf_export.py` checks every HF copy before it is served.** It reads the safetensors
    headers and refuses any of these:
    - FP8 tensors;
    - `*_scale_inv` or `*.weight_scale` tensors;
    - tensor names that differ from the SFT model's;
    - shapes that differ from the SFT model's.

    Under the BF16 config, such a copy would be misread without any error.

### Design: MRPD's ReTool protocol on miles' token machinery

MRPD's ReTool is the basis rather than miles' `examples/retool_v2`, because `retool_v2` has problems
that matter here:
- Its sandbox blocks the event loop. `Popen.communicate` inside a coroutine stalls rollout for every
  tool call, so a sync-vs-async wall-clock comparison would measure the sandbox.
- Its tool-call reward shaping reads a field that is never written.
- It has no trajectory length cap.

This repo keeps MRPD's conversation protocol byte-identical: system prompt, tool spec, stop at
`</tool_call>`, observation layout, action parsing, and 16 turns. A test checks it against the Qwen
chat template.

Tokens are appended with miles' own bookkeeping, never re-tokenized, so the following work unchanged:
- rollout log-probs;
- weight versions;
- prefill re-scoring;
- fully-async retract.

The sandbox is non-blocking (`asyncio.create_subprocess_exec`). Intentional differences from MRPD,
held equal across levels:
- FSDP (Megatron only in the precision branch);
- TP=1 engines;
- SGLang's default chunked prefill;
- no "memory usage too high" tool error.

### Long-horizon analysis

- `--dump-rollouts` saves every step's rollouts, with per-turn spans, rollout log-probs and weight
  versions. That gives mismatch, IS ratio and clipping per turn and position. The dumps are large, so
  use it on analysis runs only.
- To sweep the horizon, run `--max-seq-len 8192/16384/32768` and `--max-tool-calls 4/8/16`, each with
  its own `--exp-name`.

### Layout

```
retool_miles/   protocol.py (MRPD protocol), sandbox.py, generate_retool.py, reward.py, metrics.py
scripts/        run_retool.py (launcher), prepare_megatron.py, patch_sglang_fp8.py (auto-applied),
                eval_all.sh, eval_checkpoints.sh, convert_megatron_to_hf.py, check_hf_export.py,
                collect_wallclock.py
tests/          CPU tests: protocol, sandbox, metrics, SGLang patch, multi-turn generate vs a fake SGLang,
                launcher args, eval scripts (interrupt/resume with a fake MRPD)
```
