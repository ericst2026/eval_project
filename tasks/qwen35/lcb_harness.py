# LiveCodeBench test runner, ported from the official lcb_runner/evaluation/testing_util.py
# (github.com/LiveCodeBench/LiveCodeBench, MIT): same import prelude, same wrapping of stdin
# programs into a function, same stdin mocking, same output comparison (stripped lines, then
# Decimal element-wise), stop at the first failing test. Per-test limit 6 s as run_test's
# default: enforced by a watchdog thread (signal.alarm does not exist on Windows) on top of the
# sandbox's own limit for the whole program. evalkit appends: SOLUTION, TESTS, then main().
# Exit without error = all tests passed; any exception = failed.
import _thread
import ast
import builtins
import json
import sys
import threading
from decimal import Decimal
from io import StringIO
from types import ModuleType

PER_TEST_TIMEOUT_S = 6

import_string = "from string import *\nfrom re import *\nfrom datetime import *\nfrom collections import *\nfrom heapq import *\nfrom bisect import *\nfrom copy import *\nfrom math import *\nfrom random import *\nfrom statistics import *\nfrom itertools import *\nfrom functools import *\nfrom operator import *\nfrom io import *\nfrom sys import *\nfrom json import *\nfrom builtins import *\nfrom typing import *\nimport string\nimport re\nimport datetime\nimport collections\nimport heapq\nimport bisect\nimport copy\nimport math\nimport random\nimport statistics\nimport itertools\nimport functools\nimport operator\nimport io\nimport sys\nimport json\nsys.setrecursionlimit(50000)\n"  # noqa: E501


class TestFailed(AssertionError):
    pass


class Capturing(list):
    def __enter__(self):
        self._stdout = sys.stdout
        sys.stdout = self._stringio = StringIO()
        self._stringio.close = lambda x=None: 1
        return self

    def __exit__(self, *args):
        self.append(self._stringio.getvalue())
        del self._stringio
        sys.stdout = self._stdout


class MockBuffer:
    def __init__(self, inputs):
        self.inputs = inputs.encode("utf-8")

    def read(self, *args):
        return self.inputs

    def readline(self, *args):
        return self.inputs.split(b"\n")[0] + b"\n"


class MockStdinWithBuffer:
    def __init__(self, inputs):
        self.inputs = inputs
        self._stringio = StringIO(inputs)
        self.buffer = MockBuffer(inputs)

    def read(self, *args):
        return self.inputs

    def readline(self, *args):
        return self._stringio.readline(*args)

    def readlines(self, *args):
        return self.inputs.split("\n")

    def __getattr__(self, name):
        return getattr(self._stringio, name)


def clean_if_name(code):
    try:
        astree = ast.parse(code)
        last_block = astree.body[-1]
        if isinstance(last_block, ast.If):
            if ast.unparse(last_block.test).strip() == "__name__ == '__main__'":
                code = ast.unparse(astree.body[:-1]) + "\n" + ast.unparse(last_block.body)
    except Exception:  # noqa: BLE001
        pass
    return code


def make_function(code):
    try:
        import_stmts, other = [], []
        for stmt in ast.parse(code).body:
            (import_stmts if isinstance(stmt, (ast.Import, ast.ImportFrom)) else other).append(stmt)
        function_ast = ast.FunctionDef(
            name="wrapped_function",
            args=ast.arguments(posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]),
            body=other, decorator_list=[], lineno=-1)
        return import_string + "\n" + ast.unparse(import_stmts) + "\n" + ast.unparse(function_ast)
    except Exception:  # noqa: BLE001
        return code


def call_method(method, inputs):
    """The official patches, applied by hand: unittest.mock imports asyncio -> ssl, which
    subclasses socket.socket, and evalkit's sandbox replaces socket.socket (no network)."""
    if isinstance(inputs, list):
        inputs = "\n".join(inputs)
    inputs_line_iterator = iter(inputs.split("\n"))
    mock_stdin = MockStdinWithBuffer(inputs)
    mock_stdin.readline = lambda *args: next(inputs_line_iterator)   # as @patch("sys.stdin.readline")
    mock_stdin.readlines = lambda *args: inputs.split("\n")
    mock_stdin.read = lambda *args: inputs
    saved_stdin, saved_open = sys.stdin, builtins.open
    sys.stdin = mock_stdin
    builtins.open = lambda *args, **kwargs: StringIO(inputs)          # as mock_open(read_data=inputs)
    try:
        return method()
    except SystemExit:
        pass
    finally:
        sys.stdin, builtins.open = saved_stdin, saved_open


def compile_code(code):
    tmp_sol = ModuleType("tmp_sol", "")
    exec(code, tmp_sol.__dict__)
    return tmp_sol.Solution() if "class Solution" in code else tmp_sol


class Watchdog:
    """Interrupts the main thread after PER_TEST_TIMEOUT_S (KeyboardInterrupt = time limit exceeded)."""

    def __enter__(self):
        self.timer = threading.Timer(PER_TEST_TIMEOUT_S, _thread.interrupt_main)
        self.timer.daemon = True
        self.timer.start()
        return self

    def __exit__(self, *args):
        self.timer.cancel()


def run_timed(fn):
    try:
        with Watchdog():
            return fn()
    except KeyboardInterrupt:
        raise TestFailed("Time Limit Exceeded") from None


def to_decimals(line):
    try:
        return [Decimal(x) for x in line.split()]
    except Exception:  # noqa: BLE001
        return None


def stripped_lines(val):
    return [line.strip() for line in val.strip().split("\n")]


def grade_call_based(code, inputs, outputs, fn_name):
    compiled = compile_code(import_string + "\n\n" + code)
    method = getattr(compiled, fn_name, None)
    if method is None:
        raise TestFailed(f"function {fn_name} not found")
    for raw_in, raw_out in zip(inputs, outputs, strict=False):
        args = [json.loads(line) for line in raw_in.split("\n")]
        expected = json.loads(raw_out)
        prediction = run_timed(lambda args=args: method(*args))
        if isinstance(prediction, tuple):
            prediction = list(prediction)
        if prediction != expected:
            raise TestFailed("Wrong Answer")


def grade_stdio(code, inputs, outputs):
    compiled = compile_code(make_function(clean_if_name(code)))
    method = getattr(compiled, "wrapped_function", None)
    if method is None:
        raise TestFailed("wrapped_function not found")
    for raw_in, raw_out in zip(inputs, outputs, strict=False):
        with Capturing() as captured:
            run_timed(lambda raw_in=raw_in: call_method(method, raw_in))
        got, want = stripped_lines(captured[0]), stripped_lines(raw_out)
        if len(got) != len(want):
            raise TestFailed("Wrong answer: mismatched output length")
        for g, w in zip(got, want, strict=True):
            if g == w:
                continue
            dg, dw = to_decimals(g), to_decimals(w)
            if dg is None or dw is None or dg != dw:
                raise TestFailed("Wrong Answer")


def main(solution, tests):
    if not solution.strip():
        raise TestFailed("no code in the answer")
    if tests["fn_name"]:
        grade_call_based(solution, tests["inputs"], tests["outputs"], tests["fn_name"])
    else:
        grade_stdio(solution, tests["inputs"], tests["outputs"])
