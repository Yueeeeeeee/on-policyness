# On-policyness × long-horizon multi-turn RL (ReTool on miles)

**Question.** How much does on-policyness matter for multi-turn tool-use RL (ReTool, up to 16 tool
calls and 16k tokens per trajectory) when the comparison is **fair in wall-clock time**?

| Level | `--level` | Weights that generate rollout k | How |
|---|---|---|---|
| (1) strict on-policy | `strict` | θ_k; trainer and engine log-probs bitwise equal | miles true-on-policy: deterministic, batch-invariant kernels, FA3, rollout log-probs re-scored by prefill |
| (2) ordinary sync | `sync` | θ_k | colocated, ordinary kernels |
| (3) staleness exactly 1 | `one-step` | θ_{k-1}, one version per trajectory | `train_async.py`: rollout k+1 overlaps training on k; weights update only after it finishes |
| (4) staleness ≤ N | `fully-async --staleness N` | θ_{k-N..k-1}, version may change mid-trajectory | `--fully-async --max-weight-staleness N --async-submit-within-staleness` |

## Design: MRPD's ReTool protocol on miles' token-level machinery

Both ReTool implementations were compared: miles `examples/retool_v2` at commit `8c1b4fc` and
MRPD's `train/src/generate_with_retool.py` + `tool_sandbox.py`. MRPD's is the better basis for this
study; `retool_v2` has problems that matter here:

| | miles `retool_v2` | MRPD ReTool | this repo |
|---|---|---|---|
| Sandbox vs. event loop | **blocks it**: `Popen.communicate` inside a coroutine stalls the whole rollout loop for each tool call (up to 120 s) | `asyncio.to_thread`, capped at min(32, cpu+4) threads | `asyncio.create_subprocess_exec`, non-blocking, semaphore 128 |
| Tool | no sympy/numpy, stateless | sympy/numpy preloaded; "stateful notebook" (replays successful cells) | same as MRPD |
| Reward | tool-call shaping reads `metadata["tool_call_count"]`, which is never written, so the bonus is always 0 | ±1 strict `\boxed{}`, no shaping | same as MRPD |
| Length budget | 8192 per turn, no trajectory cap | 16384 per trajectory | `--max-seq-len 16384` |
| Start point / eval | internal SFT ckpt, dapo-17k, aime24 only | public SFT ckpt, `math-train`, 6 benchmarks, published expert numbers | same as MRPD |
| Trainer | Megatron (**`--true-on-policy-mode` raises NotImplementedError on Megatron in this miles**) | slime Megatron | **FSDP** for all four levels |

The first row is the decisive one. When tool latency depends on how many trajectories are in flight,
a sync-vs-async wall-clock comparison measures the sandbox, not on-policyness.

What this repo does:
- **Conversation protocol is byte-identical to MRPD**: system prompt, tool spec, stop at
  `</tool_call>`, observation layout, action-parsing priority, invalid-action feedback, 16 turns /
  16 tool calls. A test checks that our prompt + one tool call + its observation render exactly as
  the Qwen chat template renders the SFT conversation.
- **Token bookkeeping is miles' own** (`compute_request_payload`, `update_sample_from_response`,
  `append_observation_tokens`). Turns are appended, never re-rendered or re-tokenized, so rollout
  log-probs, weight versions, prefill recompute and fully-async retract work unchanged.

Deliberate deviations from MRPD's run, held equal across all four levels:
- FSDP instead of Megatron.
- TP=1 rollout engines.
- SGLang's default chunked-prefill size instead of MRPD's 4096, which was set for 40 GB A100s.
- Non-blocking sandbox.
- MRPD's "memory usage too high" tool error is removed. It measured the rollout actor's RSS, not the
  child process.

## Layout

```
retool_miles/
  protocol.py         MRPD protocol (pure functions)
  sandbox.py          stateful Python sandbox (MRPD semantics, non-blocking)
  generate_retool.py  --custom-generate-function-path
  reward.py           --custom-rm-path
  metrics.py          --custom-rollout-log-function-path: per-step decode-vs-prefill log-prob check
scripts/
  run_retool.py         one launcher for all four levels and the Megatron FP8 branch (--dry-run, --check-args)
  prepare_megatron.py   SFT ckpt -> BF16 torch_dist (trainer) + block-wise FP8 HF copy (SGLang), Megatron branch only
  eval_checkpoints.sh   every saved step -> HF (FSDP: converted; Megatron: its BF16 export) -> MRPD's eval harness
  collect_wallclock.py  joins eval results with wall-clock; table, CSV, plot
tests/                  35 CPU tests: protocol, sandbox, metrics, multi-turn generate against a fake SGLang
```

## Setup

### 1. Host

- One 8×H100 (80 GB) node per training run. The launcher runs `ray stop` and `pkill sglang` before it
  starts, so **only one run per node at a time**.
- A separate GPU node, or the same node after training, for evaluation.
- A host directory mounted as `/work` in every container. Budget for:
  - the SFT checkpoint (~8 GB);
  - per run, one weights-only checkpoint every 20 steps (15 for 300 steps, up to 25 for async runs);
  - temporary HF copies during eval.

  Plan for several hundred GB per run.

```bash
export WORK=/data/onpolicyness          # any host path
mkdir -p $WORK/{ckpt,data,runs}
```

### 2. Container (pinned)

The code was written and checked against miles commit `8c1b4fc` (2026-12-17). The image built right
after it is `dev-202612180536`.

```bash
docker pull radixark/miles:dev-202612180536
docker run -it --gpus all --ipc=host --shm-size=32g \
  --ulimit memlock=-1 --ulimit stack=67108864 --network=host \
  -v $WORK:/work --name onpolicyness radixark/miles:dev-202612180536 /bin/bash
```

Inside the container, miles is installed editable at `/root/miles`. Check that it is at `8c1b4fc`. If it
is not, check it out; the install is editable, so a checkout is enough:

```bash
git -C /root/miles log -1 --format='%h %ci'
# if it is not 8c1b4fc:
git -C /root/miles fetch --depth 1 origin 8c1b4fc5240216c9dcbf0dd02ab6291584a11c04
git -C /root/miles checkout 8c1b4fc5240216c9dcbf0dd02ab6291584a11c04
```

### 3. Code, checkpoint, data

```bash
cd /work
git clone https://github.com/Yueeeeeeee/on-policyness.git /work/on-policyness
git clone https://github.com/Yueeeeeeee/MRPD /work/MRPD    # only its eval harness is used; no submodules needed

hf download baohao/Math_Qwen3-4B-Instruct-2507_SFT --local-dir /work/ckpt/Math_Qwen3-4B-Instruct-2507_SFT
hf download baohao/math-train --repo-type dataset --local-dir /work/data/math-train   # -> train.jsonl

wandb login        # W&B cloud (api.forge.coreweave.com since wandb 0.3x); a private server: --host <url>
# Stores the key in ~/.netrc. Do not pass the key on the command line: miles prints the job command
# in its logs. W&B is on by default (--wandb off to disable). The launcher prints what it found; if
# there are no credentials, the job fails at wandb.init instead of silently logging nothing.
```

These are the launcher's default paths. Override them with `--hf-checkpoint`, `--prompt-data` and
`--save-root`.

### 4. Sanity checks (no GPU needed)

```bash
cd /work/on-policyness
# the SFT checkpoint's tokenizer and chat template are identical to Qwen3-4B-Instruct-2507's
QWEN3_TOKENIZER_DIR=/work/ckpt/Math_Qwen3-4B-Instruct-2507_SFT python -m pytest -q   # expect 38 passed
python scripts/run_retool.py --level strict --dry-run             # inspect the resolved command
# miles' full argument parsing + validation, in-process (no Ray, no GPUs): catches what would otherwise
# fail only after `ray job submit`. Run it for every level you are about to launch.
for lvl in strict sync one-step; do python scripts/run_retool.py --level $lvl --check-args; done
python scripts/run_retool.py --level fully-async --staleness 4 --check-args
```

## Running the experiment

```bash
cd /work/on-policyness
mkdir -p /work/logs
python scripts/run_retool.py --level strict 2>&1 | tee /work/logs/strict_s1234.log
python scripts/run_retool.py --level sync   2>&1 | tee /work/logs/sync_s1234.log
python scripts/run_retool.py --level one-step    2>&1 | tee /work/logs/one-step-a2_s1234.log
python scripts/run_retool.py --level fully-async --staleness 2 2>&1 | tee /work/logs/fa2-a2_s1234.log  # and 4, 8
# repeat each with --seed 1 / 2 / 3
```

Every level uses `--correction tis` by default (see the protocol below), so run names end in
`_tis_s<seed>`. For seed 1234:
- The strict run is `strict_rollout-logprobs_s1234`. Under strict ρ ≡ 1 (abs_diff = 0 at every step),
  so it is identical to `tis` and is not rerun. New strict seeds get `_tis_` names.
- `sync_tis_s1234` is the sync run.
- The `rollout-logprobs` sync, one-step and fully-async runs belong to the correction ablation.

`strict` and `sync` default to 300 steps; the async levels default to 500 and are stopped at the
wall-clock budget T (see the protocol below). The async levels default to `--actor-gpus 2`, the
split that won the pilot (2 vs 4) described there.
With only 2 trainer GPUs, the FSDP async trainer packs at most 16384 tokens per micro-batch
(`--max-tokens-per-gpu`, vs 32768 when colocated): 32k tokens of fp32 logits over Qwen3's 152k vocab
run out of memory next to half the Adam state. One 16k trajectory still fits. This only changes how
samples are packed into micro-batches, not the loss or the gradient.

The launcher streams the Ray job's output. If a run fails, the launcher's last lines are only a
`CalledProcessError` from `ray job submit`. The actual error is earlier in the stream:

```bash
grep -n -m 5 -E "Traceback|Error|error:" /work/logs/strict_s1234.log
ray job list --address http://127.0.0.1:8265             # then: ray job logs <submission_id> --address ...
```

**Why the async levels take `--actor-gpus`.** All four levels use the same 8 GPUs; only how they are
shared differs.
- `strict` and `sync` colocate: trainer and engines time-share all 8 GPUs, so there is nothing to split.
- The async levels cannot colocate in this miles: `train_async.py` requires `--fully-async` for
  colocation, and `--fully-async --colocate` rejects FSDP. Generation and training run concurrently on
  disjoint GPUs, so the node must be split. `--actor-gpus A` gives A GPUs to the trainer and 8−A to the
  SGLang engines.

The split is part of what an async system costs, not an extra resource, but it is a tuning knob the
sync levels do not have. Tuning it for async and not for sync would favour async. See the protocol
below for how it is chosen.

Each run writes to `/work/runs/onpolicyness/<name>/`. The name is `<level>_<correction>_s<seed>`;
async levels add the split, e.g. `one-step-a2_…` or `fully-async-n2-a2_…`, so pilots at different
splits never share a directory and never resume from each other. The directory holds:
- `run_meta.json`: launch time and the full command;
- `iter_XXXXXXX/{model,meta.json}`: FSDP checkpoints, `meta.json` holds the save timestamp;
- W&B logs, if enabled.

**Recipe** (MRPD's math expert):
- GRPO, 64 prompts × 8 samples, lr 1e-6 constant, eps-clip 0.2 / 0.28, no KL or entropy terms,
  temperature 1.
- 16 turns / 16 tool calls, 16384 tokens per trajectory (prompt + every turn + every tool output).
- 300 steps for `strict` / `sync` (64 prompts per step, so 3 epochs of the 6400 training problems);
  async levels run to the wall-clock budget T. MRPD's script defaults to 500, but its paper reports
  300 steps.
- **One optimizer step per rollout.** Under sync, the PPO ratio therefore starts at 1. Any distance
  between the behaviour and target policies then comes only from train/inference mismatch (sync) or
  staleness (async), never from multi-epoch PPO drift.

**Off-policy correction** (`--correction`, held fixed across levels). The study uses `tis`, the
default: PPO clip 0.2 / 0.28 plus truncated importance sampling at 2.0. It is the decoupled form of
https://fengyao.notion.site/off-policy-rl, the same as slime's `--use-tis` and verl's
`decoupled_token_is(2.0)`. With θ_old the trainer's weights when the batch is scored, per token:
- r = π_θ / π_trainer(θ_old): the PPO ratio against the trainer's own recompute, clipped at
  0.2 / 0.28;
- w = clamp(π_trainer(θ_old) / π_rollout, 0, 2.0): detached, multiplied onto the clipped loss.

The clip bounds only how far the update moves within a batch. With one optimizer step per rollout,
r ≡ 1 and the clip is inactive. Mismatch, and staleness on the async levels, enter only through w,
the same way for both signs of A. On FSDP the recompute is the forward-only pass miles runs anyway,
so `tis` adds no cost. On Megatron miles may reuse the training forward, which is equivalent.
Under `strict` the two sides' log-probs are bitwise equal, so w ≡ 1 and every choice coincides.

**Why not `rollout-logprobs`** (MRPD's choice, and this study's original one). It takes the PPO ratio
against the engine's log-probs, so mismatch and staleness enter the single-sided clip. With
ρ = π_trainer/π_rollout and one step per rollout, the gradient weight is ρ, except:
- a token with A<0 and ρ<0.8 gets zero gradient, so a bad tail token is never pushed down;
- a token with A>0 and ρ>1.28 gets zero gradient;
- a token with A<0 and ρ>1.28 is pushed down with no upper bound.

Sampled tokens tend to have ρ<1 (E_μ[log ρ] = −KL(μ‖π)), which is where this asymmetry lands. In
practice, at the same mismatch (abs_diff ≈ 0.0095), rollout entropy behaves as follows. All runs are
seed 1234, 25-step means, W&B `onpolicyness-retool`:

| sync run | correction | entropy, step 0 → 150 → 275 | reward at 275 |
|---|---|---|---|
| `strict_rollout-logprobs_s1234` | (r ≡ 1, w ≡ 1) | 0.118 → 0.116 → 0.122 | 0.32 |
| `sync_rollout-logprobs_s1234` | `rollout-logprobs` | 0.119 → 0.255 → 0.493 | 0.20 |
| `sync_tis_s1234` | `tis` | 0.118 → 0.118 → 0.127 | 0.33 |
| `sync_none_s1234` | `none` | 0.118 → 0.121 → 0.123 | 0.28 |
| `sync_symmask_s1234` | IcePop window [0.8, 1.28], both signs | 0.121 → 0.104 → (0.097 at 200) | — |

The `rollout-logprobs` one-step and fully-async runs drift the same way, about 50 steps later. So the
drift comes from masking by the sign of A, not from mismatch itself:
- masking only the A<0 tail raises entropy;
- masking both signs lowers it;
- masking neither keeps it flat.

These runs are reported as a correction ablation, separate from the four-level comparison.

Ablation choices:
- `rollout-logprobs`: as above.
- `none`: ratio against the trainer's recompute, no weight; mismatch and staleness are left
  uncorrected.
- symmetric mask, with `--exp-name` so it does not share `sync_none`'s directory:

```bash
python scripts/run_retool.py --level sync --correction rollout-logprobs   # -> sync_rollout-logprobs_s1234
python scripts/run_retool.py --level sync --correction none               # -> sync_none_s1234
python scripts/run_retool.py --level sync --correction none --exp-name sync_symmask_s1234 \
  --extra-args "--get-mismatch-metrics --custom-tis-function-path miles.backends.training_utils.loss.hub.corrections.icepop_function --tis-clip-low 0.8 --tis-clip 1.28"
```

Under `tis`, check that `pg_clipfrac` and `ppo_kl` stay 0 and `tis_clipfrac` (ρ > 2) stays near 0.
In the symmetric-mask run, `tis_clipfrac` is the masked fraction.

## Megatron branch: FP8 rollout × sync / async

FP8 rollout runs only on Megatron:
- in miles `8c1b4fc`, FSDP rejects FP8 checkpoints and never quantizes at weight sync;
- slime has removed FSDP altogether (#1664), and its FP8 path is Megatron-only too.

So this branch is its own 2×2, compared within itself:

| `--backend megatron` | `--level sync` | `--level one-step` |
|---|---|---|
| `--rollout-precision bf16` | baseline | staleness only |
| `--rollout-precision fp8` | precision mismatch only | both |

It answers three questions:
- the cost of FP8 rollout (BF16 vs. FP8 under sync);
- whether the async trend reproduces on a second trainer (BF16 row);
- whether precision mismatch and staleness compound (the FP8 one-step cell).

`strict` is not in this branch.

**How FP8 rollout works.** SGLang serves a block-wise FP8 copy of the SFT checkpoint (e4m3, 128×128
blocks, the layout of Qwen's own Qwen3-4B-FP8). The trainer stays BF16 from a torch_dist copy. Every
weight sync re-quantizes the trainer's BF16 weights into the same FP8 blocks (miles'
`quantizer_fp8.py`). This is mode 1 in miles' low-precision guide, with Qwen3-4B as its reference recipe.

**SGLang patch (applied automatically).** The image's SGLang cannot serve block-wise FP8 Qwen3 as
shipped. Neither our FP8 copy nor Qwen's own `Qwen3-4B-Instruct-2507-FP8` starts: both fail
`assert in_dtype in _SUPPORTED_INPUT_DTYPES` at the first forward. The cause is in miles' SGLang fork
(sglang-miles `0feda416`, "True on-policy training"). `Qwen3Attention.forward` and `Qwen2MLP.forward`
cast the activation to the projection's `weight.dtype`, and for an FP8 layer that dtype is
`float8_e4m3fn`. The bug is still present in `dev-202612232259` (SGLang v1.0.1).

`scripts/patch_sglang_fp8.py` makes the cast target `params_dtype` instead (bf16). For BF16 layers the
two are the same, so BF16 runs behave identically.

**There is nothing to do by hand.** `run_retool.py` applies the patch at the start of every
`--rollout-precision fp8` launch, in whatever container it runs in, including a freshly created one.
The patch is idempotent and keeps `<file>.orig`. The first lines of the log show what it did:
`[patch_sglang_fp8] .../qwen3.py: patched 2 sites` in a new container, `already patched` on a relaunch.
If the SGLang source has changed and the patch no longer applies, the launcher stops before starting
Ray, so the run never gets as far as the FP8 assert.

Everything else matches the FSDP branch: recipe, `--correction tis`, 8 GPUs, TP=1
rollout engines, offline eval and the wall-clock definition. Megatron itself runs at TP=2, as in MRPD's
Qwen3-4B preset.

The metrics match too. miles skips Megatron's forward-only scoring pass on its own whenever one
optimizer step per rollout makes the pass redundant. Without that pass there is no `rollout/entropy`
and no `rollout/log_probs`. Entropy is this study's drift diagnostic.

The launcher therefore passes `--use-rollout-entropy`. That keeps the pass and adds entropy to it, as
FSDP always does. No loss term reads it, and on FSDP the pass costs about 10 s of a 390 s step.

Megatron runs launched before this flag was added (2026-12-24) have no `rollout/entropy`.
Restart them.

```bash
# once: BF16 torch_dist for the trainer, block-wise FP8 HF copy for SGLang (both next to the SFT ckpt)
python scripts/prepare_megatron.py

for p in bf16 fp8; do
  python scripts/run_retool.py --backend megatron --level sync     --rollout-precision $p --check-args
  python scripts/run_retool.py --backend megatron --level one-step --rollout-precision $p --check-args
done

# once per node, before the first FP8 run: verify the FP8 weight sync (see below). One step, exits by itself.
python scripts/run_retool.py --backend megatron --level sync --rollout-precision fp8 --num-rollout 1 \
  --exp-name wcheck-fp8 --extra-args "--check-weight-update-equal" 2>&1 | tee /work/logs/wcheck-fp8.log
grep -o "num_exceed=[0-9]*" /work/logs/wcheck-fp8.log | sort | uniq -c   # expect only num_exceed=0
rm -rf /work/runs/onpolicyness/wcheck-fp8

python scripts/run_retool.py --backend megatron --level sync --rollout-precision bf16 2>&1 | tee /work/logs/mg-sync-bf16_tis_s1234.log
python scripts/run_retool.py --backend megatron --level sync --rollout-precision fp8  2>&1 | tee /work/logs/mg-sync-fp8_tis_s1234.log
# one-step: --actor-gpus 2 by default (the pilot's winner; must be even, since Megatron runs TP=2)
python scripts/run_retool.py --backend megatron --level one-step --rollout-precision bf16 2>&1 | tee /work/logs/mg-one-step-a2-bf16_tis_s1234.log
python scripts/run_retool.py --backend megatron --level one-step --rollout-precision fp8  2>&1 | tee /work/logs/mg-one-step-a2-fp8_tis_s1234.log
```

The FP8 commands need no extra step: the SGLang patch above is applied by the launcher.

Run directories are named `mg-<level>[-a<actor_gpus>]-<precision>_<correction>_s<seed>`, e.g.
`mg-sync-fp8_tis_s1234` or `mg-one-step-a2-fp8_tis_s1234`. Step counts and
the wall-clock budget follow the same rules as the FSDP branch. The Megatron branch's budget T is
`mg-sync-bf16`'s time for 300 steps, not FSDP `sync`'s.

Use the same split in the BF16 and FP8 one-step runs (the default, 2). If you re-pilot the split on
Megatron, do it at BF16; FP8 changes rollout speed, not the trainer.

**Checkpoints and eval.** Each save writes a BF16 HF export to `<run>/hf/rollout_<id>`. The export
copies `config.json` from `--hf-checkpoint`, which for FP8 runs is the FP8 copy. `eval_checkpoints.sh`
therefore serves each export with the BF16 SFT config, so every arm is evaluated as the BF16 model it
trained. Results are labelled by optimizer steps (`eval/iter_<id+1>`), like the FSDP branch, and
`collect_wallclock.py` reports `backend` and `rollout_precision` columns.

**The FP8 weight-sync check (`wcheck-fp8` above).** miles' `--check-weight-update-equal` snapshots
every engine tensor right after SGLang loads the FP8 checkpoint. It then overwrites the tensors with
garbage. After the first sync it compares the engine's tensors with the snapshot, bit for bit. The
trainer starts from the same SFT weights, so a pass means two things:
- every weight reached the engines;
- the sync-time quantizer (`fp8_blockwise_cast`) gives the same FP8 blocks and scales, up to one-ulp rounding, as
  `prepare_megatron.py`'s offline conversion.

It runs under a throwaway name because the check changes startup time, and the wall-clock runs must
not include it.

**The expected outcome is a "failure" that counts as a pass.** The engine-side comparison is
bitwise. Unlike the generic weight check, it does not allow quantization error. The offline converter
and the sync-time quantizer round a few elements per tensor differently, so the check raises
`check tensor equality failed` and the run stops after the first sync. It never gets to a rollout.

Read the listed tensors instead of the exception. Measured on an H100 (W&B run `csq6o6k5`):
- The norms, the embedding and some projections were bitwise equal.
- Every other projection showed `num_exceed=0`, `mean_abs_err` ~1e-13 and `max_abs_err` ≤ 3e-6.
  That is a handful of one-ulp FP8 flips among tens of millions of elements.

A broken sync looks completely different. Tensors the sync missed keep the garbage written before it,
so their errors are of order 1 and `num_exceed` is large. Shutdown tracebacks after the check (killed
engines, `SIGQUIT`) are part of the stop. So are `/freeze_gc` connection-refused tracebacks before
"fired up".

**What to check on the first FP8 steps.**
- `train_rollout_logprob_abs_diff` should be clearly larger than in `mg-sync-bf16`; that gap is the
  precision mismatch being studied.
- `pg_clipfrac` should not run away.
- Rewards should keep improving across steps. If they do not, the weight sync may not be reaching the
  FP8 engines.

## Evaluation

Evaluation runs in a **separate container** on GPUs no training run uses, so it never enters a run's
wall-clock. It uses MRPD's own harness (same prompt, sandbox, and `oat` grader as the paper). Every
saved FSDP checkpoint is converted to HF with miles' `tools/convert_fsdp_to_hf.py` first; Megatron
runs already save BF16 HF exports (see the Megatron branch).

```bash
# in a fresh container from the same image, with /work mounted
pip install math-verify latex2sympy2_extended          # MRPD grader deps missing from the image
for run in /work/runs/onpolicyness/*/; do
  MRPD_ROOT=/work/MRPD bash /work/on-policyness/scripts/eval_checkpoints.sh "$run"
done
python /work/on-policyness/scripts/collect_wallclock.py /work/runs/onpolicyness/* --csv results.csv --plot results.png
```

- Already-evaluated steps are skipped, so the loop can be re-run while training continues.
- HF copies are deleted after evaluation unless `KEEP_HF=1`.
- Each checkpoint costs about 6.6k trajectories on 8 GPUs (SGLang dp=8, MRPD's default).

### Data

**Training set:** `baohao/math-train`, 6400 problems (6374 distinct), single user message + label.

**Evaluation sets:** MRPD's six, disjoint from training except for the near-duplicates below.

| Set | Problems | Samples per problem | Near-duplicates of training problems (similarity > 0.9) |
|---|---|---|---|
| aime24 | 30 | 8 | 0 |
| aime25 | 30 | 8 | 0 |
| amc23 | 40 | 8 | 4 |
| minerva_math | 272 | 4 | 0 |
| olympiadbench | 675 | 4 | 9 |
| math500 | 500 | 4 | 4 |

- **Eval settings** match training: temperature 1.0, top-p 1, 16384 tokens per trajectory, up to 16
  turns. The metric is mean pass@1.
- **Timed-out samples are dropped from the accuracy** (1200 s cap per trajectory) rather than counted
  wrong. `collect_wallclock.py` reports `max_timeout_rate` and warns above 1%.
- The near-duplicates affect every level equally, so they do not bias level-vs-level comparisons.
  Report a version without them alongside absolute numbers.
- AIME alone is noisy: 30 problems × 8 samples gives a standard error of a few points. Use the
  six-set mean (~1550 problems) as the headline metric. Raise `NUM_SAMPLES_HARD` (e.g. to 32) if AIME
  is reported on its own.

## Wall-clock-fair protocol

**Held fixed:**
- the same 8×H100 node;
- the same recipe and correction;
- the FSDP trainer with FA3, SGLang with fa3 (the Megatron branch is compared only within itself);
- TP=1, one GPU per engine.

**What varies is exactly what is being compared:**
- `strict` pays for deterministic kernels and the prefill re-scoring.
- The async levels split the node between trainer and rollout. Choose the split with the same small
  budget for every async level, so the knob does not quietly favour one of them:
  - a ~10-step pilot at `--actor-gpus 2` and `4`, e.g.
    `python scripts/run_retool.py --level one-step --actor-gpus 4 --num-rollout 10 --wandb off`;
  - **done:** 2 had the lower seconds per step, so `--actor-gpus 2` is now the default for every async
    level on both backends;
  - `6` would only be worth testing if the trainer were the bottleneck at `4` (rollout waiting for
    training); with 2 winning, rollout is the bottleneck, so it is not needed;
  - `1` is skipped: a single trainer GPU cannot hold 4B with full Adam state at 16k tokens, and
    Megatron's TP=2 needs an even split anyway;
  - report all pilot numbers, and count the pilots' GPU-hours as tuning cost when comparing against
    `sync`, which needs none;
  - delete the pilot directories before the main runs. A main run at the default split has the same
    directory name as the `-a2` pilot and would resume from its checkpoint.

  MRPD's async runs were rollout-bound and used 2 train / 6 rollout on A100s.

**Wall-clock definition.** Wall-clock at step N is the save time minus the launch time. The save time
is the timestamp in `iter_N/meta.json` on FSDP, and the time the `.complete` marker of
`hf/rollout_<N-1>` was written on Megatron. It includes startup, every rollout and training step, and the saves; it excludes eval.
For restarted runs, the downtime between launches is removed.

**Reporting:**
- Mean accuracy vs. hours (main plot) and vs. steps (secondary plot).
- Headline numbers: best accuracy within a fixed budget T (the time `sync` needs for 300 steps), and
  time to reach `sync`'s step-300 accuracy.
- The async levels take more steps in the same time; they default to 500 steps and are stopped at T.
  `strict` may reach T before step 300; letting it finish 300 steps also gives the equal-steps view.
- ≥ 2–3 seeds per level.

## Pre-flight checklist

All four FSDP levels have run on GPUs: strict, sync and the async split pilot, plus fully-async under
`rollout-logprobs`. So has `tis` on sync. Not yet run: `tis` on the async levels, and the whole
Megatron branch. Check these on their first steps:

1. **Start point.** Evaluate the SFT checkpoint itself in the eval container:
   `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 EVAL_OUTPUT_ROOT=/work/runs/sft_eval bash /work/MRPD/scripts/eval/math.sh /work/ckpt/Math_Qwen3-4B-Instruct-2507_SFT`.
   The thread limits matter: on a many-core node, without them the sandbox's 4 GB address-space cap
   turns every sympy call into `MemoryError`. `eval_checkpoints.sh` and the training sandbox set them
   already.
   The six-set mean should be close to the SFT initialization's reasoning average in MRPD's table (47.3).
2. **`strict` is really strict on multi-turn.** Both numbers must be exactly 0 from the first steps on.
   miles verified this only on single-turn.
   - `train/train_rollout_logprob_abs_diff`: trainer vs. prefill re-score.
   - `rollout/decode_prefill/abs_diff_max`: the decode-path log-probs the sampler used vs. the prefill
     re-score, logged by `retool_miles/metrics.py`.

   If either is non-zero, `rollout/decode_prefill/turn*_token_diff_frac` shows which turn it starts
   at, and `--no-strict-prefill-recompute` measures decode against the trainer directly.
3. **`sync`.** `train_rollout_logprob_abs_diff` should be small and non-zero.
   Under `tis`, `train/pg_clipfrac` and `train/ppo_kl` should be 0 and `train/tis_clipfrac` should
   be near 0. On the async levels `tis_clipfrac` may be a little higher, since staleness enters w.
4. **`one-step`.** The weight-version lag should be exactly 1.
5. **`fully-async`.** Check the staleness distribution under `rollout/fully_async/*` (≤ N). Also check
   that it runs at all: miles' fully-async e2e tests use Megatron, so **FSDP + fully-async has no
   upstream test coverage**. Treat the first pilot of this level as that test.
6. **Throughput.** If the SGLang logs show frequent KV retraction at 16k context, cap in-flight
   requests with `--sglang-server-concurrency`. MRPD hit this; see the notes in its
   `teacher_grpo_math.sh`.
7. **FP8 rollout (Megatron).**
   - Verified on an H100: with the SGLang patch, the FP8 copy loads, captures CUDA graphs and answers
     correctly.
   - Also verified: the first Megatron → SGLang FP8 weight sync reaches every tensor and reproduces
     the offline FP8 blocks up to one-ulp rounding (`wcheck-fp8`, see the Megatron section).
   - Not yet run on GPUs: FP8 rollouts and training steps.
   - On the first `mg-sync-fp8` steps, check that `train_rollout_logprob_abs_diff` is above
     `mg-sync-bf16`'s and stays flat.
8. **Restarts.** The default `--no-save-optim` saves weights only. Resuming from such a checkpoint
   silently resets Adam. Pass `--keep-optimizer` if interruptions are likely; otherwise restart a
   failed run from scratch.

## Long-horizon analysis

- `--dump-rollouts` saves every step's rollouts. These are large; enable it only on analysis runs.
  Each sample carries `metadata.turn_spans`, the position of every model turn in the response. Together
  with `rollout_log_probs` and `weight_versions`, this gives mismatch, IS ratio and clip fraction per
  turn and per token position, plus how many weight versions a single trajectory mixed.
- Sweep the horizon: `--max-seq-len 8192/16384/32768` and `--max-tool-calls 4/8/16`. This shows
  whether the effect of on-policyness grows with horizon. These are not in the run name, so give each
  sweep point its own `--exp-name` (otherwise it resumes from the default run's directory).
