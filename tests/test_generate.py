"""Drive generate_retool.generate end to end against a scripted fake SGLang engine.

miles itself is not importable on a laptop, so the handful of miles helpers the generate function
uses are stubbed with minimal versions that follow the real ones' contracts (token-in-token-out,
loss mask / rollout log-prob alignment, max_seq_len capping). Needs a Qwen3 tokenizer.
"""

import asyncio
import enum
import json
import os
import sys
import types
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest

TOKENIZER_DIR = os.environ.get("QWEN3_TOKENIZER_DIR")
pytestmark = pytest.mark.skipif(not TOKENIZER_DIR, reason="set QWEN3_TOKENIZER_DIR")


# ----------------------------------------------------------------------------- miles stubs


class Status(enum.Enum):
    PENDING = "pending"
    COMPLETED = "completed"
    TRUNCATED = "truncated"
    ABORTED = "aborted"


@dataclass
class Sample:
    prompt: object = ""
    tokens: list = field(default_factory=list)
    response: str = ""
    response_length: int = 0
    label: str = None
    loss_mask: list = None
    rollout_log_probs: list = None
    status: Status = Status.PENDING
    metadata: dict = field(default_factory=dict)
    kv_cache_namespace: str = None
    request_priority: int = None
    Status = Status


@dataclass
class GenerateFnInput:
    state: object
    sample: Sample
    sampling_params: dict
    evaluation: bool

    @property
    def args(self):
        return self.state.args


@dataclass
class GenerateFnOutput:
    samples: object


def compute_request_payload(args, input_ids, sampling_params, *, evaluation=False, kv_cache_namespace=None, request_priority=None):
    params = dict(sampling_params)
    max_new = params.pop("max_new_tokens", args.rollout_max_response_len)
    max_new = min(max_new, args.max_seq_len - len(input_ids))
    if max_new <= 0:
        return None, Status.TRUNCATED
    return {"input_ids": list(input_ids), "sampling_params": {**params, "max_new_tokens": max_new}, "return_logprob": True}, None


def compute_routing_headers(args, sample):
    return {}


async def update_sample_from_response(args, sample, payload, output, update_loss_mask=False, tokenizer=None):
    pairs = output["meta_info"].get("output_token_logprobs") or []
    sample.tokens = sample.tokens + [t for _, t in pairs]
    sample.response_length += len(pairs)
    sample.response += output["text"]
    sample.rollout_log_probs = (sample.rollout_log_probs or []) + [lp for lp, _ in pairs]
    if update_loss_mask:
        sample.loss_mask = (sample.loss_mask or []) + [1] * len(pairs)
    sample.status = {"length": Status.TRUNCATED, "abort": Status.ABORTED, "stop": Status.COMPLETED}[
        output["meta_info"]["finish_reason"]["type"]
    ]


def append_observation_tokens(sample, token_ids, *, tokenizer):
    sample.response += tokenizer.decode(token_ids)
    sample.response_length += len(token_ids)
    sample.tokens += token_ids
    sample.loss_mask += [0] * len(token_ids)
    sample.rollout_log_probs += [0.0] * len(token_ids)


ENGINE = {"script": [], "requests": []}


async def post_generate(args, url, payload, headers=None):
    ENGINE["requests"].append(payload)
    text, finish = ENGINE["script"].pop(0)
    ids = TOK.encode(text, add_special_tokens=False)
    ids = ids[: payload["sampling_params"]["max_new_tokens"]]
    if len(ids) == payload["sampling_params"]["max_new_tokens"] and finish == "stop":
        finish = "length"
    return {
        "text": TOK.decode(ids, skip_special_tokens=True),
        "meta_info": {"finish_reason": {"type": finish}, "output_token_logprobs": [(-0.5, i) for i in ids]},
    }


def _install_stubs():
    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m

    for pkg in ["miles", "miles.rollout", "miles.rollout.generate_utils", "miles.router", "miles.router.dynamo", "miles.utils"]:
        mod(pkg)
    mod("miles.rollout.base_types", GenerateFnInput=GenerateFnInput, GenerateFnOutput=GenerateFnOutput)
    mod(
        "miles.rollout.generate_utils.generate_endpoint_utils",
        compute_request_payload=compute_request_payload,
        compute_routing_headers=compute_routing_headers,
        update_sample_from_response=update_sample_from_response,
    )
    mod("miles.rollout.generate_utils.tool_call_utils", append_observation_tokens=append_observation_tokens)
    mod("miles.router.dynamo.api_client", post_generate=post_generate)
    mod("miles.utils.types", Sample=Sample)


TOK = None


@pytest.fixture(scope="module", autouse=True)
def setup():
    global TOK
    from transformers import AutoTokenizer

    TOK = AutoTokenizer.from_pretrained(TOKENIZER_DIR)
    _install_stubs()
    yield


def _args(**overrides):
    base = dict(
        partial_rollout=False,
        max_seq_len=16384,
        rollout_max_response_len=16384,
        sglang_router_ip="x",
        sglang_router_port=0,
        retool_max_turns=16,
        retool_max_tool_calls=16,
        retool_tool_timeout=30.0,
        retool_sample_timeout=120.0,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _run(script, **arg_overrides):
    from retool_miles.generate_retool import generate

    ENGINE["script"] = list(script)
    ENGINE["requests"] = []
    args = _args(**arg_overrides)
    inp = GenerateFnInput(
        state=SimpleNamespace(args=args, tokenizer=TOK),
        sample=Sample(prompt=[{"role": "user", "content": "What is 1+1?"}], label="2"),
        sampling_params={"temperature": 1.0, "max_new_tokens": 16384},
        evaluation=False,
    )
    return asyncio.run(generate(inp)).samples


CALL = '<tool_call>\n{"name": "code_interpreter", "arguments": {"code": "print(1+1)"}}\n</tool_call>'


def test_tool_then_answer_is_append_only_and_aligned():
    from retool_miles.protocol import render_prompt

    s = _run([(f"Let me compute.\n{CALL}", "stop"), ("So the answer is \\boxed{2}.<|im_end|>", "stop")])
    prompt_ids = TOK.encode(render_prompt([{"role": "user", "content": "What is 1+1?"}]), add_special_tokens=False)

    # every request carries exactly the token list being trained on
    req1, req2 = ENGINE["requests"]
    assert req1["input_ids"] == prompt_ids
    assert s.tokens[: len(req2["input_ids"])] == req2["input_ids"]
    assert "</tool_call>" in req1["sampling_params"]["stop"] and req1["sampling_params"]["no_stop_trim"]

    n = len(s.tokens) - len(prompt_ids)
    assert s.response_length == n == len(s.loss_mask) == len(s.rollout_log_probs)

    full = TOK.decode(s.tokens, skip_special_tokens=False)
    assert "</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\n2\n</tool_response><|im_end|>\n<|im_start|>assistant\nSo the answer" in full
    # loss only on the model's own tokens
    masked = TOK.decode([t for t, m in zip(s.tokens[len(prompt_ids):], s.loss_mask) if m == 0], skip_special_tokens=False)
    assert masked.startswith("<|im_end|>\n<|im_start|>user\n<tool_response>") and masked.endswith("<|im_start|>assistant\n")
    # re-tokenizing the whole trajectory gives the same ids (no merges across the seams)
    assert TOK.encode(full, add_special_tokens=False) == s.tokens

    assert s.status == Status.COMPLETED
    assert s.metadata["tool_call_count"] == 1 and s.metadata["end_reason"] == "answer"
    assert len(s.metadata["turn_spans"]) == 2


def test_invalid_action_feedback_counts_as_tool_call():
    s = _run([("I am not sure.<|im_end|>", "stop"), ("\\boxed{2}<|im_end|>", "stop")], retool_max_tool_calls=1)
    # turn closed by the model: the observation must not add a second <|im_end|>
    full = TOK.decode(s.tokens, skip_special_tokens=False)
    assert "I am not sure.<|im_end|>\n<|im_start|>user\n<tool_response>\nThe previous action is invalid." in full
    # max_tool_calls=1 stops after the first observation
    assert s.metadata["end_reason"] == "max_tool_calls" and len(ENGINE["requests"]) == 1


def test_context_budget_truncates():
    long_turn = "x " * 400 + CALL
    s = _run([(long_turn, "stop")] * 5, max_seq_len=900)
    assert s.status == Status.TRUNCATED
    assert len(s.tokens) <= 900
    assert s.response_length == len(s.loss_mask) == len(s.rollout_log_probs)


def test_tokenizer_panic_on_observation_truncates_instead_of_crashing(monkeypatch):
    class PanicException(BaseException):  # what pyo3 raises; not an Exception subclass
        pass

    real_encode = TOK.encode

    def encode(text, *a, **kw):
        if "<tool_response>" in text and "<|im_start|>system" not in text:  # observations only
            raise PanicException("Onig: Regex search error: retry-limit-in-match over")
        return real_encode(text, *a, **kw)

    monkeypatch.setattr(TOK, "encode", encode)
    s = _run([(CALL, "stop")])
    assert s.status == Status.TRUNCATED and s.metadata["end_reason"] == "obs_encode_error"
    assert s.response_length == len(s.loss_mask) == len(s.rollout_log_probs)


def test_huge_observation_is_rejected_without_tokenizing(monkeypatch):
    import retool_miles.generate_retool as g

    async def run(self, code):
        return "1" * 3_000_000  # > 128 chars/token x remaining budget

    monkeypatch.setattr(g.PythonSession, "run", run)
    real_encode = TOK.encode
    seen = []
    monkeypatch.setattr(TOK, "encode", lambda text, *a, **kw: seen.append(len(text)) or real_encode(text, *a, **kw))
    s = _run([(CALL, "stop")])
    assert s.status == Status.TRUNCATED and s.metadata["end_reason"] == "context"
    assert max(seen) < 100_000  # only the prompt was tokenized


def test_abort_marks_sample_aborted():
    s = _run([("partial", "abort")])
    assert s.status == Status.ABORTED and s.metadata["end_reason"] == "abort"


def test_max_chars_per_token_bound_holds_for_the_tokenizer():
    from retool_miles.generate_retool import _MAX_CHARS_PER_TOKEN

    assert max(len(TOK.decode([i])) for i in range(len(TOK))) <= _MAX_CHARS_PER_TOKEN
