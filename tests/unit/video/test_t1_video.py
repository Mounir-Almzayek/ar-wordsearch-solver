import csv
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from ar_wordsearch.metrics.timing import FrameRates
from ar_wordsearch.video.preprocess import Settings, preprocess
from ar_wordsearch.video.source import FramePacket, VideoSource
from scripts.t1 import t1_preview


def test_directory_skips_bad_files_and_ignores_subdirectories(tmp_path, caplog):
    (tmp_path / "0.png").write_bytes(b"invalid")
    (tmp_path / "other").mkdir()
    for name, value in [("z.png", 11), ("a.PNG", 89), ("other/x.png", 70)]:
        assert cv2.imwrite(str(tmp_path / name), np.full((20, 13), value, np.uint8))
    source = VideoSource(tmp_path)
    first, second = source.read(), source.read()
    assert first.bgr.shape == (20, 13, 3)
    assert first.frame_id == 0 and second.frame_id == 1
    assert first.timestamp <= second.timestamp
    assert (first.bgr == 89).all() and (second.bgr == 11).all()
    assert source.read() is None
    assert "0.png" in caplog.text
    source.close()
    with pytest.raises(RuntimeError):
        source.read()


def test_bad_sources(tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError):
        VideoSource(tmp_path / "missing.avi")
    with pytest.raises(ValueError):
        VideoSource(tmp_path)
    (tmp_path / "broken.jpg").write_bytes(b"bad")
    with pytest.raises(OSError):
        VideoSource(tmp_path).read()
    capture = Mock()
    capture.isOpened.return_value = False
    monkeypatch.setattr(cv2, "VideoCapture", lambda *args: capture)
    with pytest.raises(OSError):
        VideoSource(1)
    capture.release.assert_called_once()


def test_video_resolution_and_eof(tmp_path):
    path = tmp_path / "input.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (96, 54))
    assert writer.isOpened()
    for value in (20, 80):
        writer.write(np.full((54, 96, 3), value, np.uint8))
    writer.release()
    source = VideoSource(path)
    try:
        for value in (20, 80):
            frame = source.read()
            assert frame.bgr.shape == (54, 96, 3)
            assert frame.bgr.mean() == pytest.approx(value, abs=3)
        assert source.read() is None
    finally:
        source.close()


def test_camera_disconnect_releases_and_records(monkeypatch, tmp_path, caplog):
    caplog.set_level("INFO")
    capture = Mock()
    capture.read.side_effect = [(True, np.zeros((40, 52, 3), np.uint8)), (False, None)]
    monkeypatch.setattr(cv2, "VideoCapture", lambda *args: capture)
    source = VideoSource(1, cv2.CAP_DSHOW)
    with pytest.raises(OSError, match="Camera read"):
        t1_preview.run(
            source, Settings(), tmp_path, tmp_path, headless=True, step=False, limit=None
        )
    capture.set.assert_any_call(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    capture.set.assert_any_call(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    assert "52x40" in caplog.text
    capture.release.assert_called_once()
    with next(tmp_path.glob("*.csv")).open() as stream:
        (row,) = csv.DictReader(stream)
    assert row["filter_ms"] == row["display_ms"] == row["resize_ms"] == "skipped"
    assert float(row["total_ms"]) >= float(row["read_ms"])
    assert float(row["fps"]) > 0


@pytest.mark.parametrize("key", [27, ord("q")])
def test_preview_keys_save_original_and_quit(tmp_path, monkeypatch, key):
    image = np.zeros((30, 50, 3), np.uint8)
    image[:, :25, 2] = 255
    assert cv2.imwrite(str(tmp_path / "input.png"), image)
    source = VideoSource(tmp_path)
    keys = iter([ord(k) for k in "pdddrs"] + [key])
    windows = Mock()
    monkeypatch.setattr(cv2, "imshow", windows)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *args: 1)
    monkeypatch.setattr(cv2, "waitKey", lambda delay: next(keys))
    monkeypatch.setattr(cv2, "destroyAllWindows", Mock())
    folder = tmp_path / "shots"
    t1_preview.run(
        source, Settings(clahe=True), tmp_path, folder, headless=False, step=False, limit=None
    )
    assert windows.call_count == 7
    cv2.destroyAllWindows.assert_called_once()
    assert source.closed and source.count == 1
    saved = cv2.imread(str(next(folder.glob("*.png"))))
    np.testing.assert_array_equal(image, saved)


@pytest.mark.parametrize("threshold", ["otsu", "adaptive"])
def test_preprocessing_preserves_bgr_and_mapping(threshold):
    raw = np.full((721, 1281, 3), 230, np.uint8)
    raw[320:400, 635:645] = 15
    original = raw.copy()
    data = preprocess(
        FramePacket(0, 0, raw), Settings(threshold=threshold, noise_filter="gaussian", clahe=True)
    )
    np.testing.assert_array_equal(raw, original)
    assert data.gray_small.shape == (360, 640)
    assert data.scale_x == 640 / 1281 and data.scale_y == 360 / 721
    point = (1091.13, 446.6)
    assert data.to_full(*data.to_small(*point)) == pytest.approx(point)
    assert data.binary.shape == data.gray_full.shape == raw.shape[:2]
    assert data.binary[350, 640] == 255 and data.binary[0, 0] == 0
    assert set(np.unique(data.binary)) == {0, 255}
    assert data.quality > 0
    assert {stage for stage, ms in data.timings_ms.items() if ms is None} == {"watermark"}
    for stage in ("gray", "quality", "filter", "clahe", "resize", "threshold"):
        assert data.timings_ms[stage] >= 0


@pytest.mark.parametrize(
    "options", [{"width": 0}, {"kernel": 4}, {"cell_px": -1}, {"noise_filter": "bad"}]
)
def test_invalid_config(options):
    with pytest.raises(ValueError):
        Settings(**options)


def test_invalid_frame():
    with pytest.raises(ValueError):
        preprocess(FramePacket(0, 0, np.zeros((10, 10), np.uint8)))


def test_fps_window_and_experiment_median():
    rates = FrameRates(2)
    assert rates.add(10) == 100
    rates.add(20)
    rates.add(60)
    assert rates.rolling == 25
    rates.recent.clear()
    assert rates.median == 50 and rates.rolling == 0


def test_image_single_step_and_resume(tmp_path, monkeypatch):
    for name in ("1.png", "2.png", "3.png"):
        assert cv2.imwrite(str(tmp_path / name), np.zeros((16, 24, 3), np.uint8))
    source = VideoSource(tmp_path)
    keys = iter([ord("n"), ord("p"), 255])
    monkeypatch.setattr(cv2, "imshow", Mock())
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *args: 1)
    monkeypatch.setattr(cv2, "waitKey", lambda delay: next(keys))
    monkeypatch.setattr(cv2, "destroyAllWindows", Mock())
    t1_preview.run(source, Settings(), tmp_path, tmp_path, headless=False, step=True, limit=None)
    assert source.count == 3 and source.closed
