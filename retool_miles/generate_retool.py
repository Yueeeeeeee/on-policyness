"""Multi-turn ReTool generate function for miles (--custom-generate-function-path).

Protocol (prompt, stop at </tool_call>, observation layout, action parsing, turn / tool-call limits)
is MRPD's, so the MRPD cold-start checkpoint is on-distribution. Token bookkeeping is miles' own
(compute_request_payload / update_sample_from_response / append_observation_tokens), so every
per-token field miles tracks (rollout log probs, weight versions, sampling masks, R3 rows) stays
aligned and the true-on-policy / prefill-recompute / fully-async paths work unchanged.

Token-in-token-out, append-only: the request of turn k is exactly the token list that is trained on,
nothing is re-rendered or re-tokenized between turns.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from copy import deepcopy

import numpy as np
from miles.rollout.base_types import GenerateFnInput, GenerateFnOutput
from miles.rollout.generate_utils.generate_endpoint_utils import (
    compute_request_payload,
    compute_routing_headers,
    update_sample_from_response,
)
from miles.rollout.generate_utils.tool_call_utils import append_observation_tokens
from miles.router.dynamo.api_client import post_generate
from miles.utils.types import Sample

from .metrics import DECODE_LOGPROBS_KEY
from .protocol import (
    EMPTY_CODE_MESSAGE,
    IM_END,
    INVALID_ACTION_MESSAGE,
    merged_stop,
    parse_action,
    render_observation,
    render_prompt,
)
from .sandbox import PythonSession

logger = logging.getLogger(__name__)

# MRPD leaves this many tokens of headroom under the context budget.
_CONTEXT_SAFETY = 16
# Longest decoded token in the Qwen3 vocab is 128 characters, so a text of n characters has at least
# n / 128 tokens. Lets an observation that cannot fit be rejected without tokenizing it.
_MAX_CHARS_PER_TOKEN = 128


async def generate(input: GenerateFnInput) -> GenerateFnOutput:
    args = input.args
    sample = deepcopy(input.sample)
    tokenizer = input.state.tokenizer
    assert not args.partial_rollout, "ReTool generate does not support --partial-rollout"
    assert args.max_seq_len, "set --max-seq-len: it is the whole-trajectory token budget (MRPD: 16384)"

    url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"
    im_end_id = tokenizer.convert_tokens_to_ids(IM_END)

    prompt_ids = tokenizer.encode(render_prompt(sample.prompt), add_special_tokens=False)
    prompt_len = len(prompt_ids)
    sample.tokens = list(prompt_ids)

    sampling_params = dict(input.sampling_params)
    sampling_params["stop"] = merged_stop(sampling_params.get("stop"))
    sampling_params["no_stop_trim"] = True

    budget = args.max_seq_len - _CONTEXT_SAFETY
    session = PythonSession(timeout=args.retool_tool_timeout)
    state = {"tool_calls": 0, "turns": 0, "turn_spans": [], "end": "max_turns"}

    async def run_turns() -> None:
        for _ in range(args.retool_max_turns):
            if len(sample.tokens) >= budget:
                sample.status = Sample.Status.TRUNCATED
                state["end"] = "context"
                return

            params = dict(sampling_params)
            params["max_new_tokens"] = min(
                params.get("max_new_tokens", args.rollout_max_response_len), budget - len(sample.tokens)
            )
            payload, halt_status = compute_request_payload(
                args,
                sample.tokens,
                params,
                evaluation=input.evaluation,
                kv_cache_namespace=sample.kv_cache_namespace,
                request_priority=sample.request_priority,
            )
            if payload is None:
                sample.status = halt_status
                state["end"] = "context"
                return

            turn_start = len(sample.tokens)
            output = await post_generate(args, url, payload, headers=compute_routing_headers(args, sample))
            finish = output["meta_info"]["finish_reason"]["type"]
            if finish != "abort" and not output["meta_info"].get("output_token_logprobs"):
                # No per-token log probs: nothing to build the importance ratio on. Abort the sample
                # (miles drops or retries the group) rather than fabricate log p = 0.
                sample.status = Sample.Status.ABORTED
                state["end"] = "no_logprobs"
                return
            await update_sample_from_response(
                args, sample, payload=payload, output=output, update_loss_mask=True, tokenizer=tokenizer
            )
            state["turns"] += 1
            state["turn_spans"].append([turn_start - prompt_len, len(sample.tokens) - prompt_len])

            if finish in ("abort", "length"):
                state["end"] = finish
                return

            turn_ids = sample.tokens[turn_start:]
            turn_text = tokenizer.decode(turn_ids, skip_special_tokens=False)
            action, content = parse_action(turn_text)
            if action == "answer":
                state["end"] = "answer"
                return
            if args.retool_max_tool_calls <= 0 or args.retool_max_turns == 1:
                state["end"] = "no_tools"
                return

            if action == "code":
                code = content.strip()
                tool_output = str(await session.run(code)) if code else EMPTY_CODE_MESSAGE
            else:
                tool_output = INVALID_ACTION_MESSAGE

            closed = bool(turn_ids) and turn_ids[-1] == im_end_id
            obs_text = render_observation(tool_output, closed)
            if len(obs_text) > _MAX_CHARS_PER_TOKEN * (budget - len(sample.tokens)):
                # Cannot fit even at the longest token in the vocab: the same outcome as the budget check
                # below, without tokenizing a possibly multi-MB print on the event loop.
                sample.status = Sample.Status.TRUNCATED
                state["end"] = "context"
                return
            try:
                obs_ids = tokenizer.encode(obs_text, add_special_tokens=False)
            except (KeyboardInterrupt, SystemExit, asyncio.CancelledError):
                raise
            except BaseException as e:
                # A pathological tool output (e.g. a huge run of whitespace) can exhaust the Rust
                # tokenizer's regex backtracking limit. That raises pyo3's PanicException, a
                # BaseException, which would otherwise propagate through the rollout's gather and
                # kill the whole job. End the sample like an observation that does not fit.
                logger.warning(
                    "ReTool: tokenizer failed on a %d-char tool output (%s: %s); truncating the sample",
                    len(tool_output), type(e).__name__, str(e)[:200],
                )
                sample.status = Sample.Status.TRUNCATED
                state["end"] = "obs_encode_error"
                return
            if len(sample.tokens) + len(obs_ids) > budget:
                # An observation the model could never answer is not worth its (masked) tokens.
                sample.status = Sample.Status.TRUNCATED
                state["end"] = "context"
                return
            append_observation_tokens(sample, obs_ids, tokenizer=tokenizer)
            # MRPD counts every observation (invalid-action feedback included) against the limit.
            state["tool_calls"] += 1
            if state["tool_calls"] >= args.retool_max_tool_calls:
                state["end"] = "max_tool_calls"
                return

    try:
        await asyncio.wait_for(run_turns(), timeout=args.retool_sample_timeout)
    except asyncio.TimeoutError:
        # Turns already appended are complete and consistent; keep them.
        logger.warning("ReTool sample timed out after %.0fs (%d turns)", args.retool_sample_timeout, state["turns"])
        sample.status = Sample.Status.TRUNCATED
        state["end"] = "timeout"

    if sample.loss_mask is None:  # aborted before the first token
        sample.loss_mask = []
    if sample.rollout_log_probs is None:
        sample.rollout_log_probs = []

    if sample.metadata is None:
        sample.metadata = {}
    if getattr(args, "recompute_logprobs_via_prefill", False) and not input.evaluation:
        # Keep the decode-path log-probs that the prefill recompute is about to overwrite;
        # retool_miles.metrics compares the two every step.
        sample.metadata[DECODE_LOGPROBS_KEY] = np.asarray(sample.rollout_log_probs, dtype=np.float64)
    sample.metadata.update(
        # Not "round_number": miles turns that key into multi_turn_metric/* with numpy scalars that its
        # event logger cannot serialize (PydanticSerializationError at the first train step).
        # retool_miles.metrics logs the same statistics instead.
        tool_call_count=state["tool_calls"],
        num_turns=state["turns"],
        end_reason=state["end"],
        # Response-relative [start, end) of every model turn, for per-turn mismatch / staleness analysis.
        turn_spans=state["turn_spans"],
    )
    return GenerateFnOutput(samples=sample)


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--retool-max-turns", type=int, default=16)
    parser.add_argument("--retool-max-tool-calls", type=int, default=16)
    parser.add_argument("--retool-tool-timeout", type=float, default=120.0, help="seconds per code cell")
    parser.add_argument(
        "--retool-sample-timeout",
        type=float,
        default=1800.0,
        help="wall-clock cap on one whole trajectory; last line of defence against a hung request or tool",
    )


generate.add_arguments = _add_arguments
