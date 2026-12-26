import csv
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from ar_wordsearch.video.preprocess import Settings, preprocess
from ar_wordsearch.video.source import FramePacket, VideoSource
from ar_wordsearch.video.watermark import calibrate_watermark
from scripts.t1 import t1_preview


def add_overlay(frame):
    marked = frame.copy()
    cv2.putText(marked, "SAMPLE", (35, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return marked


@pytest.fixture
def calibration(tmp_path):
    for i in range(9):
        frame = np.full((120, 240, 3), 110 + 7 * i, np.uint8)
        x = i * 19
        frame[:, x : x + 4] = 15
        assert cv2.imwrite(str(tmp_path / f"{i}.png"), add_overlay(frame))
    return calibrate_watermark(tmp_path)


def test_removal_preserves_input_and_unaffected_pixels(calibration):
    clean = np.full((120, 240, 3), 165, np.uint8)
    clean[28:60, 68:72] = 12
    raw = add_overlay(clean)
    original = raw.copy()
    packet = FramePacket(0, 0, raw)
    processed = preprocess(packet, Settings(watermark=calibration))
    assert processed.timings_ms["watermark"] > 0
    restored = processed.cleaned_bgr
    np.testing.assert_array_equal(raw, original)
    np.testing.assert_array_equal(processed.gray_full, cv2.cvtColor(restored, cv2.COLOR_BGR2GRAY))
    affected = np.zeros(clean.shape[:2], np.uint8)
    affected[calibration.region] = cv2.dilate(calibration.strokes, None)
    np.testing.assert_array_equal(restored[affected == 0], raw[affected == 0])
    assert cv2.norm(clean, restored, cv2.NORM_L1) < cv2.norm(clean, raw, cv2.NORM_L1)
    assert preprocess(packet).cleaned_bgr is None
    assert calibration.remove(clean) is clean
    with pytest.raises(ValueError, match="resolution"):
        calibration.remove(clean[::2])


def test_invalid_samples(tmp_path):
    with pytest.raises(ValueError, match="at least"):
        calibrate_watermark(tmp_path)
    for i in range(7):
        assert cv2.imwrite(str(tmp_path / f"{i}.png"), np.zeros((60, 80), np.uint8))
    with pytest.raises(ValueError, match="No isolated"):
        calibrate_watermark(tmp_path)
    assert cv2.imwrite(str(tmp_path / "6.png"), np.zeros((65, 80), np.uint8))
    with pytest.raises(ValueError, match="one resolution"):
        calibrate_watermark(tmp_path)


def test_live_keys_save_both_versions(tmp_path, monkeypatch, calibration):
    frame = cv2.imread(str(tmp_path / "0.png"))
    capture = Mock()
    capture.read.return_value = (True, frame.copy())
    monkeypatch.setattr(cv2, "VideoCapture", lambda *args: capture)
    keys = iter(ord(key) for key in "pddddsq")
    monkeypatch.setattr(cv2, "waitKey", lambda delay: next(keys))
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *args: 1)
    monkeypatch.setattr(cv2, "destroyAllWindows", Mock())
    show = Mock()
    monkeypatch.setattr(cv2, "imshow", show)
    t1_preview.run(
        VideoSource(1),
        Settings(watermark=calibration),
        tmp_path,
        tmp_path / "raw",
        headless=False,
        step=False,
        limit=None,
    )
    original = cv2.imread(str(next((tmp_path / "raw").glob("*.png"))))
    cleaned = cv2.imread(str(next((tmp_path / "cleaned").glob("*.png"))))
    np.testing.assert_array_equal(frame, original)
    np.testing.assert_array_equal(calibration.remove(frame), cleaned)
    np.testing.assert_array_equal(show.call_args_list[0].args[1][72:, :240], cleaned)
    np.testing.assert_array_equal(show.call_args_list[-1].args[1][72:, :240], original)
    with next(tmp_path.glob("*.csv")).open() as stream:
        (row,) = csv.DictReader(stream)
    assert row["watermark_removed"] == "True" and float(row["watermark_ms"]) > 0
    capture.release.assert_called_once()
