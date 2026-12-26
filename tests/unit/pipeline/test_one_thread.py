import os
import subprocess
import sys

import pytest

NAMES = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


@pytest.mark.parametrize(
    "imports, given, expected",
    [
        ("import ar_wordsearch.one_thread as t, numpy", None, "True 1"),
        ("import numpy, ar_wordsearch.one_thread as t", None, "False None"),
        ("import ar_wordsearch.one_thread as t, numpy", "4", "False 4"),
        ("import ar_wordsearch.__main__, ar_wordsearch.one_thread as t", None, "True 1"),
    ],
)
def test_limit_works_only_before_numpy_and_respects_the_user(imports, given, expected):
    env = {k: v for k, v in os.environ.items() if k not in NAMES}
    if given:
        env[NAMES[0]] = given
    code = f"{imports}; import os; print(t.ACTIVE, os.environ.get({NAMES[0]!r}))"
    result = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60
    )
    assert result.stdout.strip() == expected, result.stderr
