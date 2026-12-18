"""Stateful Python sandbox with MRPD's semantics (train/src/tool_sandbox.py, subprocess backend).

Behaviour kept identical to MRPD so the tool's observations match what the SFT model and the MRPD
experts saw:
  * the same safety regex list, AST import whitelist (+ sympy / numpy) and bootstrap imports;
  * "stateful notebook" by replaying every previously *successful* cell silently before the new one;
  * output is stdout, then stderr; a failing cell prints its traceback and is not added to the state;
  * a 120 s per-call timeout and a 4 GB RLIMIT_AS inside the child.

Two deliberate changes, both about wall-clock and neither visible to the model in normal operation:
  1. The child runs through asyncio.create_subprocess_exec. MRPD used asyncio.to_thread, whose default
     executor caps concurrency at min(32, cpu+4); miles' retool_v2 calls Popen.communicate directly
     inside a coroutine and blocks the rollout event loop for the whole tool call. Either one makes tool
     latency a function of how many trajectories are in flight, which differs between sync and async
     runs and would bias a wall-clock comparison.
  2. MRPD's "memory usage too high" guard measured the RSS of the *rollout actor* (not the child) and
     returned an error to the model once it passed 12 GB. That is an infra artifact; it is dropped.
"""

from __future__ import annotations

import ast
import asyncio
import os
import re
import shutil
import sys
import tempfile

DEFAULT_IMPORT_LINES = [
    "import math",
    "import random",
    "import datetime",
    "import collections",
    "import itertools",
    "import functools",
    "import operator",
    "import statistics",
    "import decimal",
    "import fractions",
    "import sympy",
    "from sympy import *",
    "import numpy",
    "import numpy as np",
]

ALLOWED_MODULES = {
    "math",
    "random",
    "datetime",
    "collections",
    "itertools",
    "functools",
    "operator",
    "statistics",
    "decimal",
    "fractions",
    "sympy",
    "numpy",
}

DANGEROUS_PATTERNS = [
    r"import\s+os",
    r"import\s+sys",
    r"import\s+subprocess",
    r"import\s+shutil",
    r"import\s+glob",
    r"import\s+pathlib",
    r"__import__",
    r"eval\s*\(",
    r"exec\s*\(",
    r"open\s*\(",
    r"file\s*\(",
    r"input\s*\(",
    r"raw_input\s*\(",
    r"compile\s*\(",
    r"execfile\s*\(",
    r"getattr\s*\(",
    r"setattr\s*\(",
    r"delattr\s*\(",
    r"hasattr\s*\(",
    r"globals\s*\(",
    r"locals\s*\(",
    r"vars\s*\(",
    r"dir\s*\(",
    r"type\s*\(",
    r"isinstance\s*\(",
    r"issubclass\s*\(",
    r"super\s*\(",
    r"property\s*\(",
    r"staticmethod\s*\(",
    r"classmethod\s*\(",
    r"__\w+__",
]

# The wrapper imports numpy/sympy and only then caps the address space at 4 GB (RLIMIT_AS, as MRPD does).
# On a many-core node OpenBLAS/OpenMP reserve per-thread buffers at import, so the child can already sit
# near or above 4 GB of *virtual* memory and every later allocation fails with MemoryError (e.g. any
# sympy.solve). One thread per child avoids that, and 128 concurrent children should not each spawn a
# thread per core anyway.
SINGLE_THREAD_ENV = {
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
}

_SEMAPHORE: asyncio.Semaphore | None = None
_SEMAPHORE_SIZE = int(os.environ.get("RETOOL_SANDBOX_CONCURRENCY", "128"))


def _semaphore() -> asyncio.Semaphore:
    # Created lazily so it binds to the rollout actor's running loop.
    global _SEMAPHORE
    if _SEMAPHORE is None:
        _SEMAPHORE = asyncio.Semaphore(_SEMAPHORE_SIZE)
    return _SEMAPHORE


def check_code_safety(code: str) -> tuple[bool, str]:
    for pattern in DANGEROUS_PATTERNS:
        if re.search(pattern, code, re.IGNORECASE):
            return False, f"Code contains dangerous pattern: {pattern}"
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"Code contains syntax error: {exc.msg}"
    except ValueError as exc:
        return False, f"Code could not be parsed: {exc}"
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".")[0])
    for name in imports:
        if name not in ALLOWED_MODULES:
            return False, f"Import of '{name}' is not allowed"
    return True, "Code is safe"


def _indent(code: str) -> str:
    return "\n".join("    " + line for line in code.split("\n"))


def build_wrapped_code(previous_code: str, code: str) -> str:
    """The exact script MRPD runs: bootstrap imports, silent replay of prior cells, then the new cell."""
    import_block = "\n".join(DEFAULT_IMPORT_LINES)
    previous = _indent(previous_code) if previous_code else "        pass"
    return f"""import sys
import traceback
from io import StringIO
import resource

{import_block}

# Set memory limit (4GB)
try:
    resource.setrlimit(resource.RLIMIT_AS, (4 * 1024 * 1024 * 1024, -1))
except Exception:
    pass

# Redirect stdout and stderr
old_stdout = sys.stdout
old_stderr = sys.stderr
stdout_capture = StringIO()
stderr_capture = StringIO()

try:
    if {bool(previous_code)}:
        silent_stdout = StringIO()
        silent_stderr = StringIO()
        sys.stdout = silent_stdout
        sys.stderr = silent_stderr
{previous}

    sys.stdout = stdout_capture
    sys.stderr = stderr_capture

    # Current user code
{_indent(code)}

    # Get output
    stdout_output = stdout_capture.getvalue()
    stderr_output = stderr_capture.getvalue()

    # Restore standard output
    sys.stdout = old_stdout
    sys.stderr = old_stderr

    # Return result
    result = ""
    if stdout_output:
          result += stdout_output
    if stderr_output:
          if result and not result.endswith("\\n"):
                result += "\\n"
          result += stderr_output

    print(result)

except Exception as e:
    # Restore standard output
    sys.stdout = old_stdout
    sys.stderr = old_stderr

    # Return error information
    error_msg = f"{{str(e)}}\\nTraceback:\\n{{traceback.format_exc()}}"
    print(error_msg)
    sys.exit(1)"""


class PythonSession:
    """One per trajectory. State = the concatenation of cells that ran successfully."""

    def __init__(self, timeout: float = 120.0, python: str | None = None):
        self.timeout = timeout
        self.python = python or sys.executable
        self._successful_code = ""

    async def run(self, code: str) -> str:
        if not code.strip():
            return "Error: No code provided"
        ok, message = check_code_safety(code)
        if not ok:
            return message

        combined = code if not self._successful_code else f"{self._successful_code}\n\n{code}"
        script = build_wrapped_code(self._successful_code, code)

        async with _semaphore():
            kind, payload = await self._execute(script)
        if kind == "ok":
            self._successful_code = combined
        return payload

    async def _execute(self, script: str) -> tuple[str, str]:
        temp_dir = tempfile.mkdtemp(prefix="retool_sandbox_")
        try:
            script_path = os.path.join(temp_dir, "code.py")
            with open(script_path, "w") as f:
                f.write(script)
            env = os.environ.copy()
            env["PYTHONPATH"] = temp_dir
            env["PYTHONUNBUFFERED"] = "1"
            # Keep the child off the GPUs it would otherwise inherit from the rollout actor.
            env["CUDA_VISIBLE_DEVICES"] = ""
            env.update(SINGLE_THREAD_ENV)
            try:
                proc = await asyncio.create_subprocess_exec(
                    self.python,
                    script_path,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    cwd=temp_dir,
                    env=env,
                    start_new_session=True,
                )
            except Exception as exc:  # noqa: BLE001
                return "err", f"Failed to execute code: {exc}"
            try:
                stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=self.timeout)
            except asyncio.TimeoutError:
                _kill(proc)
                await _reap(proc)
                return "err", f"Code execution timed out after {self.timeout:g} seconds"
            except BaseException:
                # Cancelled (sample timeout, run shutdown): never leave an orphan behind.
                _kill(proc)
                await _reap(proc)
                raise
            stdout = stdout_b.decode("utf-8", errors="replace")
            stderr = stderr_b.decode("utf-8", errors="replace")
            if proc.returncode == 0:
                return "ok", stdout.strip()
            if stdout.strip():
                return "err", stdout.strip()
            return "err", f"Process exited with code {proc.returncode}\n{stderr}"
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


def _kill(proc: asyncio.subprocess.Process) -> None:
    try:
        os.killpg(proc.pid, 9)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except ProcessLookupError:
            pass


async def _reap(proc: asyncio.subprocess.Process) -> None:
    try:
        await asyncio.wait_for(proc.wait(), timeout=5)
    except (asyncio.TimeoutError, Exception):  # noqa: BLE001
        pass
