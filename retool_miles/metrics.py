"""Per-step check that the sampler's log-probs equal the ones the trainer is matched against.

Under --level strict, miles re-scores every finished trajectory with one SGLang prefill
(--recompute-logprobs-via-prefill) and the trainer is bitwise equal to *that*
(train/train_rollout_logprob_abs_diff == 0). Tokens were sampled from the *decode* path, though, and
in a multi-turn rollout every later turn was sampled on top of a KV cache built by earlier decodes and
by prefills of tool observations, possibly in chunks. If decode and prefill differ anywhere, the
policy that generated the data is not the one being trained, and the recompute hides it.

generate_retool stashes the decode-path log-probs before the recompute overwrites them; this hook
(--custom-rollout-log-function-path retool_miles.metrics.log_rollout_data) compares the two on the
trained tokens and logs, next to miles' own rollout metrics:

  rollout/decode_prefill/abs_diff_max        must be exactly 0 for strict to be strict
  rollout/decode_prefill/abs_diff_mean
  rollout/decode_prefill/token_diff_frac     fraction of trained tokens with any difference
  rollout/decode_prefill/sample_diff_frac    fraction of samples with any difference
  rollout/decode_prefill/turn{0,1,2-3,4+}_token_diff_frac   where in the trajectory it starts

Sampler vs decode log-prob: at temperature 1, top-p 1, top-k -1 SGLang samples from softmax of the
same logits whose log_softmax it returns, so the decode log-prob is the sampling distribution up to
fp32 rounding of softmax vs log_softmax.
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)

DECODE_LOGPROBS_KEY = "decode_log_probs"
_TURN_BUCKETS = (("turn0", 0, 1), ("turn1", 1, 2), ("turn2-3", 2, 4), ("turn4+", 4, 10**9))


def compute_decode_prefill_metrics(samples) -> dict[str, float]:
    total = diff_tokens = diff_samples = compared = 0
    abs_sum = 0.0
    abs_max = 0.0
    bucket_tokens = {name: 0 for name, _, _ in _TURN_BUCKETS}
    bucket_diff = {name: 0 for name, _, _ in _TURN_BUCKETS}

    for sample in samples:
        metadata = sample.metadata or {}
        decode = metadata.pop(DECODE_LOGPROBS_KEY, None)  # do not ship it to the trainer
        if decode is None or sample.rollout_log_probs is None:
            continue
        decode = np.asarray(decode, dtype=np.float64)
        prefill = np.asarray(sample.rollout_log_probs, dtype=np.float64)
        mask = np.asarray(sample.loss_mask or [], dtype=bool)
        if not (len(decode) == len(prefill) == len(mask)):
            logger.warning("decode/prefill length mismatch: %d / %d / %d", len(decode), len(prefill), len(mask))
            continue
        compared += 1
        delta = np.abs(decode - prefill)
        trained = delta[mask]
        total += trained.size
        if trained.size:
            abs_sum += float(trained.sum())
            abs_max = max(abs_max, float(trained.max()))
            n = int((trained != 0).sum())
            diff_tokens += n
            diff_samples += n > 0
        for turn, (start, end) in enumerate(metadata.get("turn_spans", [])):
            for name, lo, hi in _TURN_BUCKETS:
                if lo <= turn < hi:
                    seg = delta[start:end][mask[start:end]]
                    bucket_tokens[name] += seg.size
                    bucket_diff[name] += int((seg != 0).sum())

    if not compared:
        return {}
    out = {
        "decode_prefill/abs_diff_max": abs_max,
        "decode_prefill/abs_diff_mean": abs_sum / max(total, 1),
        "decode_prefill/token_diff_frac": diff_tokens / max(total, 1),
        "decode_prefill/sample_diff_frac": diff_samples / compared,
    }
    for name, _, _ in _TURN_BUCKETS:
        if bucket_tokens[name]:
            out[f"decode_prefill/{name}_token_diff_frac"] = bucket_diff[name] / bucket_tokens[name]
    return out


def compute_multi_turn_metrics(samples) -> dict[str, float]:
    """Tool-use shape of the batch, as plain Python floats (logged under rollout/retool/)."""
    metas = [s.metadata for s in samples if s.metadata and "num_turns" in s.metadata]
    if not metas:
        return {}
    calls = [float(m.get("tool_call_count", 0)) for m in metas]
    turns = [float(m["num_turns"]) for m in metas]
    lengths = [float(s.response_length) for s in samples if s.metadata and "num_turns" in s.metadata]
    out = {
        "retool/tool_calls_mean": sum(calls) / len(calls),
        "retool/tool_calls_max": max(calls),
        "retool/tool_calls_min": min(calls),
        "retool/turns_mean": sum(turns) / len(turns),
        "retool/turns_max": max(turns),
        "retool/trajectory_tokens_mean": sum(lengths) / len(lengths),
        "retool/trajectory_tokens_max": max(lengths),
    }
    reasons: dict[str, int] = {}
    for m in metas:
        reasons[m.get("end_reason", "unknown")] = reasons.get(m.get("end_reason", "unknown"), 0) + 1
    for reason, n in reasons.items():
        out[f"retool/end_reason/{reason}"] = n / len(metas)
    return out


def log_rollout_data(rollout_id, args, samples, rollout_extra_metrics, rollout_time) -> bool:
    multi_turn = compute_multi_turn_metrics(samples)
    if multi_turn and rollout_extra_metrics is not None:
        rollout_extra_metrics.update({f"rollout/{k}": v for k, v in multi_turn.items()})
    metrics = compute_decode_prefill_metrics(samples)
    if metrics:
        if rollout_extra_metrics is None:
            logger.warning("rollout %s decode-vs-prefill: %s", rollout_id, metrics)
        else:
            # merged as-is into miles' default rollout log
            rollout_extra_metrics.update({f"rollout/{k}": v for k, v in metrics.items()})
        if metrics["decode_prefill/abs_diff_max"] != 0:
            logger.warning("rollout %s: decode and prefill log-probs differ: %s", rollout_id, metrics)
    return False  # keep miles' default logging
