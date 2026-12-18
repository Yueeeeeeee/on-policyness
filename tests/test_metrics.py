from types import SimpleNamespace

import numpy as np

from retool_miles.metrics import DECODE_LOGPROBS_KEY, compute_decode_prefill_metrics, log_rollout_data


def _sample(decode, prefill, mask, spans):
    return SimpleNamespace(
        metadata={DECODE_LOGPROBS_KEY: np.asarray(decode, dtype=np.float64), "turn_spans": spans},
        rollout_log_probs=list(prefill),
        loss_mask=list(mask),
    )


def test_identical_is_exactly_zero():
    s = _sample([-0.1, -0.2, 0.0, -0.3], [-0.1, -0.2, 0.0, -0.3], [1, 1, 0, 1], [[0, 2], [3, 4]])
    m = compute_decode_prefill_metrics([s])
    assert m["decode_prefill/abs_diff_max"] == 0.0
    assert m["decode_prefill/token_diff_frac"] == 0.0
    assert DECODE_LOGPROBS_KEY not in s.metadata  # not shipped to the trainer


def test_diff_only_counts_trained_tokens_and_locates_turn():
    # observation token (mask 0) differs and must be ignored; turn 1 differs by 1e-7
    s = _sample([-0.1, -0.2, -5.0, -0.3], [-0.1, -0.2, 0.0, -0.3 + 1e-7], [1, 1, 0, 1], [[0, 2], [3, 4]])
    m = compute_decode_prefill_metrics([s])
    assert 0 < m["decode_prefill/abs_diff_max"] < 1e-6
    assert m["decode_prefill/token_diff_frac"] == 1 / 3
    assert m["decode_prefill/turn0_token_diff_frac"] == 0.0
    assert m["decode_prefill/turn1_token_diff_frac"] == 1.0
    assert m["decode_prefill/sample_diff_frac"] == 1.0


def test_hook_merges_into_rollout_metrics_and_keeps_default_logging():
    s = _sample([-0.1], [-0.1], [1], [[0, 1]])
    extra = {}
    assert log_rollout_data(0, None, [s], extra, 1.0) is False
    assert extra["rollout/decode_prefill/abs_diff_max"] == 0.0


def test_no_stash_no_metrics():
    s = SimpleNamespace(metadata={}, rollout_log_probs=[-0.1], loss_mask=[1])
    assert compute_decode_prefill_metrics([s]) == {}


def test_multi_turn_metrics_are_plain_floats():
    import json

    from retool_miles.metrics import compute_multi_turn_metrics

    samples = [
        SimpleNamespace(metadata={"num_turns": 3, "tool_call_count": 2, "end_reason": "answer"}, response_length=900),
        SimpleNamespace(metadata={"num_turns": 1, "tool_call_count": 0, "end_reason": "context"}, response_length=100),
    ]
    m = compute_multi_turn_metrics(samples)
    assert m["retool/tool_calls_mean"] == 1.0 and m["retool/turns_max"] == 3.0
    assert m["retool/end_reason/answer"] == 0.5
    assert all(type(v) is float for v in m.values())
    json.dumps(m)  # what miles' event logger needs


def test_generate_does_not_emit_round_number():
    # miles turns metadata["round_number"] into numpy scalars its logger cannot serialize
    src = open("retool_miles/generate_retool.py").read()
    assert "round_number=" not in src
