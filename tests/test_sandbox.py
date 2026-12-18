import asyncio
import time

from retool_miles.sandbox import PythonSession, build_wrapped_code, check_code_safety


def run(coro):
    return asyncio.run(coro)


def test_basic_and_sympy():
    s = PythonSession()
    assert run(s.run("print(1+1)")) == "2"
    assert run(s.run("x = symbols('x')\nprint(solve(x**2-4, x))")) == "[-2, 2]"


def test_state_persists_only_for_successful_cells():
    s = PythonSession()
    assert run(s.run("a = 3")) == ""
    out = run(s.run("b = a * 2\nraise ValueError('boom')"))
    assert "boom" in out and "Traceback" in out
    # the failing cell is not part of the state; earlier output is not replayed
    assert run(s.run("print(a)")) == "3"
    assert "not defined" in run(s.run("print(b)"))


def test_child_is_single_threaded_blas():
    # `os` is not whitelisted, so go below the safety check
    script = build_wrapped_code("", "import os\nprint(os.environ['OPENBLAS_NUM_THREADS'], os.environ['OMP_NUM_THREADS'])")
    assert run(PythonSession()._execute(script)) == ("ok", "1 1")


def test_safety():
    assert not check_code_safety("import os")[0]
    assert not check_code_safety("import requests")[0]
    assert check_code_safety("import numpy as np")[0]
    s = PythonSession()
    assert run(s.run("open('x')")).startswith("Code contains dangerous pattern")


def test_timeout_kills_child():
    s = PythonSession(timeout=1)
    t0 = time.time()
    assert "timed out" in run(s.run("while True:\n    pass"))
    assert time.time() - t0 < 10


def test_does_not_block_event_loop():
    """8 concurrent 1-second cells finish in ~1s, not ~8s."""

    # `time` is not on the whitelist, so go below the safety check.
    script = build_wrapped_code("", "import time\ntime.sleep(1)\nprint('ok')")

    async def main():
        sessions = [PythonSession() for _ in range(8)]
        t0 = time.time()
        outs = await asyncio.gather(*(s._execute(script) for s in sessions))
        return outs, time.time() - t0

    outs, elapsed = run(main())
    assert outs == [("ok", "ok")] * 8
    assert elapsed < 4, elapsed
