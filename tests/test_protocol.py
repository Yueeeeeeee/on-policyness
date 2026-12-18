"""The ReTool protocol must reproduce the cold-start SFT format exactly."""

import json
import os

import pytest

from retool_miles.protocol import (
    INVALID_ACTION_MESSAGE,
    find_boxed_spans,
    merged_stop,
    parse_action,
    render_observation,
    render_prompt,
    system_prompt,
)

# System message of baohao/math-cold-start (row 0), i.e. what the SFT checkpoint was trained on.
SFT_SYSTEM = (
    "You are a helpful assistant that can use Python tools to solve mathematical problems. When you need to "
    "perform calculations, use the code_interpreter tool to execute code and get results.\n\n# Tools\n\n"
    "You may call one function at a time to assist with the user query.\n\nYou are provided with function "
    "signatures within <tools></tools> XML tags:\n<tools>\n"
    '{"type": "function", "function": {"name": "code_interpreter", "description": "A tool for executing Python '
    'code in a stateful Jupyter notebook. Use print() to see output.", "parameters": {"type": "object", '
    '"properties": {"code": {"type": "string", "description": "The Python code to execute"}}, "required": '
    '["code"]}}}\n</tools>\n\nFor each function call, return a json object with function name and arguments '
    "within <tool_call></tool_call> XML tags.\nAfter a tool is executed, you will receive the tool result in a "
    'user message wrapped in <tool_response></tool_response> tags.\n<tool_call>\n{"name": <function-name>, '
    '"arguments": <args-json-object>}\n</tool_call>'
)

USER = "Solve the following math problem step by step.\n\nWhat is 1+1?"


def test_system_prompt_matches_sft_data():
    assert system_prompt() == SFT_SYSTEM


def test_render_prompt():
    text = render_prompt([{"role": "user", "content": USER}])
    assert text == f"<|im_start|>system\n{SFT_SYSTEM}<|im_end|>\n<|im_start|>user\n{USER}<|im_end|>\n<|im_start|>assistant\n"
    # a pre-templated string prompt normalizes to the same thing
    templated = f"<|im_start|>user\n{USER}<|im_end|>\n<|im_start|>assistant\n"
    assert render_prompt(templated) == text


def test_observation_closes_open_turn_only():
    assert render_observation("2", turn_closed=False).startswith("<|im_end|>\n<|im_start|>user\n<tool_response>\n2\n")
    assert render_observation("2", turn_closed=True).startswith("\n<|im_start|>user\n")
    assert render_observation("2", True).endswith("</tool_response><|im_end|>\n<|im_start|>assistant\n")


def test_merged_stop():
    assert merged_stop(None) == ["</tool_call>"]
    assert merged_stop("x") == ["x", "</tool_call>"]
    assert merged_stop(["</tool_call>"]) == ["</tool_call>"]


@pytest.mark.parametrize(
    "text, expected",
    [
        ("so \\boxed{\\frac{a^{2}}{b}} done", ("answer", "\\frac{a^{2}}{b}")),
        ('x <tool_call>\n{"name": "code_interpreter", "arguments": {"code": "print(1)"}}\n</tool_call>', ("code", "print(1)")),
        # arguments given as a JSON string
        ('<tool_call>{"name": "code_interpreter", "arguments": "{\\"code\\": \\"print(2)\\"}"}</tool_call>', ("code", "print(2)")),
        # a raw newline inside the JSON string is tolerated (MRPD escapes it before parsing)
        ('<tool_call>{"name": "code_interpreter", "arguments": {"code": "a=1\nprint(a)"}}</tool_call>', ("code", "a=1\nprint(a)")),
        ("```python\nprint(3)\n```", ("code", "print(3)")),
        ("<code>print(4)</code>", ("code", "print(4)")),
        # a boxed answer wins over a tool call in the same turn
        ('\\boxed{5} <tool_call>{"name": "code_interpreter", "arguments": {"code": "x"}}</tool_call>', ("answer", "5")),
        ('<tool_call>{"name": "other", "arguments": {}}</tool_call>', (None, "")),
        ("just thinking", (None, "")),
    ],
)
def test_parse_action(text, expected):
    assert parse_action(text) == expected


def test_boxed_unbalanced():
    assert find_boxed_spans("\\boxed{1} and \\boxed{2") == [(0, 9, "1")]


def test_invalid_message_kept_verbatim():
    # typo included: it is what MRPD's experts and the SFT model saw
    assert INVALID_ACTION_MESSAGE.endswith("PLease try again.")


TOKENIZER_DIR = os.environ.get("QWEN3_TOKENIZER_DIR")


@pytest.mark.skipif(not TOKENIZER_DIR, reason="set QWEN3_TOKENIZER_DIR to a Qwen3-4B-Instruct-2507 tokenizer")
def test_matches_qwen_chat_template_with_tool_turn():
    """Our prompt + a model turn stopped at </tool_call> + our observation renders byte-identically to
    the Qwen chat template applied to the SFT conversation, i.e. RL rollouts stay on the SFT format."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TOKENIZER_DIR)
    call = {"name": "code_interpreter", "arguments": {"code": "print(1+1)"}}
    messages = [
        {"role": "system", "content": SFT_SYSTEM},
        {"role": "user", "content": USER},
        {"role": "assistant", "content": "Let me compute.", "tool_calls": [{"type": "function", "function": call}]},
        {"role": "tool", "content": "2"},
    ]
    expected = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    model_turn = "Let me compute.\n<tool_call>\n" + json.dumps(call) + "\n</tool_call>"
    ours = render_prompt([{"role": "user", "content": USER}]) + model_turn + render_observation("2", turn_closed=False)
    assert ours == expected
