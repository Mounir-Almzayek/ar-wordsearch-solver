import csv
import json
import sys

import cv2
import numpy as np
import pytest

from ar_wordsearch.metrics.experiments import cell_accuracy, motion_blur, psnr, variants
from ar_wordsearch.video.preprocess import Settings, denoise, sharpness
from scripts.t1 import t1_benchmark


def test_known_psnr_and_invalid_reference():
    black = np.zeros((4, 4), np.uint8)
    assert psnr(black, black) == float("inf")
    assert psnr(black, 255 - black) == 0
    assert psnr(black, black + 1) == pytest.approx(48.1308, abs=1e-4)
    for invalid in [black.astype(float), black[:2], np.dstack([black] * 3)]:
        with pytest.raises(ValueError):
            psnr(black, invalid)


def test_seeded_noise_and_filters():
    clean = np.full((128, 128), 128, np.uint8)
    first = dict(variants(clean, 10))
    second = dict(variants(clean, 10))
    for key in first:
        np.testing.assert_array_equal(first[key], second[key])
    for name, noise in [
        ("median", "salt_pepper"),
        ("gaussian", "gaussian"),
        ("bilateral", "gaussian"),
    ]:
        damaged = first[noise]
        restored = denoise(damaged, Settings(noise_filter=name))
        assert psnr(clean, restored) > psnr(clean, damaged)
    assert np.all(clean == 128)


def test_motion_blur_orientation_and_quality():
    image = np.zeros((640, 640), np.uint8)
    image[:, 320] = 255
    horizontal = motion_blur(image, 15, 0)
    vertical = motion_blur(image, 15, 90)
    assert sharpness(horizontal) < sharpness(image)
    np.testing.assert_array_equal(vertical, image)
    with pytest.raises(ValueError):
        motion_blur(image, 4, 45)


def test_cell_accuracy():
    assert cell_accuracy("ABCD", "a?cX") == 0.5
    for value in ["ABC", "1234", ""]:
        with pytest.raises(ValueError):
            cell_accuracy("ABCD", value)


def test_snapshot_benchmark_skips_psnr_and_uses_supplied_readings(tmp_path, monkeypatch):
    path = tmp_path / "frame.png"
    assert cv2.imwrite(str(path), np.full((16, 16, 3), 220, np.uint8))
    output = tmp_path / "results"
    labels = tmp_path / "labels.json"
    labels.write_text(
        json.dumps({"frame.png_snapshot_median3_adaptive": {"truth": "XYZ", "predicted": "XY?"}})
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "t1_benchmark",
            "--images",
            str(tmp_path),
            "--output",
            str(output),
            "--readings",
            str(labels),
        ],
    )
    t1_benchmark.main()
    with (output / "measurements.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 14 and all(not row["psnr_db"] for row in rows)
    assert [float(row["cell_accuracy"]) for row in rows if row["cell_accuracy"]] == [
        pytest.approx(2 / 3)
    ]
