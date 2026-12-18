"""The ReTool conversation protocol, kept byte-identical to MRPD (train/src/generate_with_retool.py).

The cold-start checkpoint (baohao/Math_Qwen3-4B-Instruct-2507_SFT, data baohao/math-cold-start) was
trained on exactly this system prompt, tool spec and observation layout, so none of it may drift:
a different system prompt or tool wording puts the policy off its SFT distribution and confounds
every comparison built on top of it.

Pure functions only (no miles / torch imports) so it is unit-testable on a laptop.
"""

from __future__ import annotations

import json
import re
from typing import Any

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful assistant that can use Python "
    "tools to solve mathematical problems. When you need "
    "to perform calculations, use the code_interpreter "
    "tool to execute code and get results."
)

TOOL_SYSTEM_PROMPT = """# Tools

You may call one function at a time to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
__TOOLS__
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags.
After a tool is executed, you will receive the tool result in a user message wrapped in <tool_response></tool_response> tags.
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>"""

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "code_interpreter",
            "description": "A tool for executing Python code in a stateful Jupyter notebook. Use print() to see output.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string", "description": "The Python code to execute"}},
                "required": ["code"],
            },
        },
    }
]

TOOL_CALL_END = "</tool_call>"
IM_END = "<|im_end|>"

INVALID_ACTION_MESSAGE = (
    "The previous action is invalid. "
    "If executing code, you should return a JSON object inside <tool_call></tool_call>. "
    "If giving the final answer, you should use the format 'Answer: \\boxed{answer}'. PLease try again."
)
EMPTY_CODE_MESSAGE = "Error: No Python code found"


# --------------------------------------------------------------------------- prompt


def system_prompt(tools: list[dict[str, Any]] | None = None) -> str:
    tools = TOOL_SPECS if tools is None else tools
    if not tools:
        return DEFAULT_SYSTEM_PROMPT
    tool_lines = "\n".join(json.dumps(tool, ensure_ascii=False) for tool in tools)
    return f"{DEFAULT_SYSTEM_PROMPT}\n\n{TOOL_SYSTEM_PROMPT.replace('__TOOLS__', tool_lines)}"


def _stringify_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    return str(content)


_TRANSCRIPT = re.compile(r"<\|im_start\|>(system|user|assistant)\n?(.*?)(?=<\|im_end\|>)<\|im_end\|>", re.DOTALL)


def normalize_prompt_messages(prompt: str | list[dict[str, Any]] | None) -> list[dict[str, str]]:
    """Same normalization as MRPD: list of {role, content}, contents stripped, empties dropped.

    Any system message in the data is kept as-is after ours (MRPD does the same); the RL data
    (baohao/math-train) carries only a single user message.
    """
    if prompt is None:
        return []
    if isinstance(prompt, str) and "<|im_start|>" in prompt:
        messages = []
        for role, content in _TRANSCRIPT.findall(prompt):
            text = content.strip()
            if text and not (role == "assistant" and not text):
                messages.append({"role": role, "content": text})
        if messages:
            return messages
    if isinstance(prompt, list):
        out = []
        for message in prompt:
            if not isinstance(message, dict):
                content = str(message)
                if content.strip():
                    out.append({"role": "user", "content": content})
                continue
            content = _stringify_content(message.get("content", ""))
            if content.strip():
                out.append({"role": message.get("role", "user"), "content": content})
        return out
    content = str(prompt)
    return [{"role": "user", "content": content}] if content.strip() else []


def render_prompt(prompt: str | list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> str:
    """MRPD's format_conversation_with_tools with no prior turns."""
    parts = [f"<|im_start|>system\n{system_prompt(tools)}<|im_end|>"]
    for message in normalize_prompt_messages(prompt):
        role = message["role"]
        if role in ("system", "user"):
            parts.append(f"<|im_start|>{role}\n{message['content']}<|im_end|>")
        elif role == "assistant":
            parts.append(f"<|im_start|>assistant\n{message['content']}\n<|im_end|>")
    parts.append("<|im_start|>assistant\n")
    return "\n".join(parts)


def prompt_to_text(prompt: str | list[dict[str, Any]]) -> str:
    """MRPD's _prompt_to_text: what the reward sees in front of the response."""
    if isinstance(prompt, str):
        return prompt
    return "\n".join(f"{m['role']}: {m['content']}" for m in normalize_prompt_messages(prompt))


def render_observation(tool_content: str, turn_closed: bool) -> str:
    """The user turn that carries a tool result.

    A turn that stopped at </tool_call> is still open, so the observation closes it with <|im_end|>.
    A turn the model ended with its own <|im_end|> is closed already.
    """
    close = "" if turn_closed else IM_END
    return (
        f"{close}\n"
        "<|im_start|>user\n"
        "<tool_response>\n"
        f"{tool_content}\n"
        "</tool_response><|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def merged_stop(existing: Any) -> list[str]:
    stops: list[str] = []
    if isinstance(existing, str):
        stops.append(existing)
    elif isinstance(existing, (list, tuple)):
        stops.extend(str(s) for s in existing)
    if TOOL_CALL_END not in stops:
        stops.append(TOOL_CALL_END)
    return stops


# --------------------------------------------------------------------------- parsing


def find_boxed_spans(text: str) -> list[tuple[int, int, str]]:
    """Top-level \\boxed{...} spans with balanced braces."""
    spans: list[tuple[int, int, str]] = []
    needle = "\\boxed{"
    i = 0
    while True:
        start = text.find(needle, i)
        if start == -1:
            break
        j = start + len(needle)
        depth = 1
        content_start = j
        while j < len(text) and depth > 0:
            ch = text[j]
            if ch == "\\" and j + 1 < len(text):
                j += 2
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    spans.append((start, j + 1, text[content_start:j]))
                    j += 1
                    break
            j += 1
        if depth != 0:
            break
        i = j
    return spans


def extract_first_tool_call(text: str) -> dict[str, Any] | None:
    match = re.search(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(1).replace("\n", "\\n"))
    except (json.JSONDecodeError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def parse_action(text: str) -> tuple[str | None, str]:
    """MRPD's postprocess_predictions. Returns ("answer", boxed) | ("code", code) | (None, "").

    Priority: any boxed answer ends the episode, then a code_interpreter tool call, then <code>
    tags, then a ```python block.
    """
    spans = find_boxed_spans(text)
    if spans:
        return "answer", spans[-1][2].strip()

    call = extract_first_tool_call(text)
    if call:
        arguments = call.get("arguments", {})
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except (json.JSONDecodeError, TypeError):
                arguments = {}
        if not isinstance(arguments, dict):
            arguments = {}
        if call.get("name") == "code_interpreter":
            code = arguments.get("code", "")
            if isinstance(code, str) and code.strip():
                return "code", code

    match = re.search(r"<code>(.*?)</code>", text, re.DOTALL)
    if match:
        return "code", match.group(1).strip()

    match = re.search(r"```python\s*(.*?)\s*```", text, re.DOTALL)
    if match:
        return "code", match.group(1).strip()

    return None, ""
