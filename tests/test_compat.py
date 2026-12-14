"""Platform fixes: math_verify scoring must work on Windows (it silently failed before)."""

import time

import pytest

from evalkit.compat import run_with_timeout


def test_math_verify_scores_equivalent_answers():
    from evalkit import offline

    offline.install()
    from math_verify import parse, verify

    assert verify(parse(r"$\frac{1}{2}$"), parse("The answer is $0.5$"))
    assert verify(parse(r"$x^2+2x+1$"), parse(r"$(x+1)^2$"))
    assert not verify(parse(r"$\boxed{42}$"), parse(r"The final answer is $41$."))


def test_minerva_math_scores_a_correct_answer():
    from evalkit import offline

    offline.install()
    from lm_eval.tasks.minerva_math import utils

    doc = {"solution": r"so the answer is $\boxed{\frac{1}{2}}$.", "answer": r"\frac{1}{2}"}
    result = utils.process_results(doc, [r"Final Answer: The final answer is $\frac{1}{2}$. I hope it is correct."])
    assert result == {"exact_match": 1, "math_verify": 1}


def test_thread_timeout_returns_the_timeout_default():
    started = time.time()
    assert run_with_timeout(time.sleep, (5,), {}, 0.2, default="timed out") == "timed out"
    assert time.time() - started < 2
    assert run_with_timeout(lambda x: x * 2, (21,), {}, 5, default=None) == 42
    with pytest.raises(ValueError):
        run_with_timeout(int, ("x",), {}, 5, default=None)
