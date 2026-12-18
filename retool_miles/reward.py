"""MRPD's ReTool reward: math_dapo strict \\boxed{} verification, +1 / -1, no tool-call shaping.

miles' retool_v2 adds a tool-call bonus to wrong answers, but reads the count from a metadata key its
own multi-turn generate never writes, so the bonus is always 0 there. Here shaping is off on purpose,
as in MRPD's runs: a plain outcome reward keeps the on-policyness comparison free of reward design.
"""

from __future__ import annotations

from miles.rollout.rm_hub.math_dapo_utils import compute_score

from .protocol import prompt_to_text


async def reward_func(args, sample, **kwargs):
    # compute_score only looks at the last 300 characters; the prompt prefix matters only for
    # responses shorter than that, and is kept for parity with MRPD.
    solution_str = prompt_to_text(sample.prompt) + sample.response
    ground_truth = sample.label if sample.label is not None else ""
    result = compute_score(solution_str, ground_truth, strict_box_verify=True)
    if result["pred"] is None:
        result["pred"] = ""
    return result
