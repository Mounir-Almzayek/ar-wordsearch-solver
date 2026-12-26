import os
import subprocess
import sys

import cv2
import numpy as np
import pytest

from ar_wordsearch.search.solver import solve
from scripts.t5 import t5_benchmark, t5_demo

WORDS = ("CAMERA", "PIXEL", "KERNEL", "EDGE", "ROBOT")


@pytest.fixture(scope="module")
def scene():
    return t5_demo.Scene(WORDS, (10, 12), cell_px=24)


def test_scene_covers_exact_uncertain_and_missing_words(scene):
    solution = scene.solution()
    status = {result.word: result.status for result in solution.results}
    assert [status[w] for w in WORDS] == ["EXACT"] * 3 + ["UNCERTAIN", "NOT_FOUND"]
    truth = solve(["".join(row) for row in scene.grid], WORDS)
    paths = {hit.path for result in truth for hit in result.hits}
    assert all(hit.path in paths for result in solution.results for hit in result.hits)


def test_puzzle_does_not_depend_on_hash_randomization():
    code = (
        "from scripts.t5.t5_demo import make_puzzle;"
        f"print(''.join(make_puzzle({WORDS!r}, (10, 10), 3).flat))"
    )
    runs = [
        subprocess.Popen(
            [sys.executable, "-c", code],
            env={**os.environ, "PYTHONHASHSEED": seed},
            stdout=subprocess.PIPE,
            text=True,
        )
        for seed in ("1", "2")
    ]
    outputs = [run.communicate(timeout=60)[0] for run in runs]
    assert len(outputs[0].strip()) == 100 and outputs[0] == outputs[1]


def test_masked_hand_receives_almost_no_paint(scene):
    report = t5_benchmark.leakage(scene, 6)
    assert report["hand_painted_without_mask_pct"] > 1
    assert report["hand_painted_with_mask_pct"] < 0.5


def test_demo_saves_frames_without_a_window(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["t5_demo", "--output", str(tmp_path), "--frames", "1"])
    t5_demo.main()
    (path,) = tmp_path.iterdir()
    assert cv2.imread(str(path)).shape == (720, 1280, 3)


def test_words_that_cannot_fit_are_rejected():
    with pytest.raises(ValueError):
        t5_demo.make_puzzle(["ABCDEFGHIJ"], (8, 8), 0)
    with pytest.raises(ValueError):
        t5_demo.simulate_reading(np.full((8, 8), "X"), "CAT")
