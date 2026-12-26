import csv
from threading import Semaphore
from time import monotonic, sleep
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from ar_wordsearch import cli
from ar_wordsearch.pipeline.controller import FrameMetrics, Step
from ar_wordsearch.video.source import FramePacket, VideoSource


class FakeController:
    def __init__(self, drawn_from=2):
        self.drawn_from = drawn_from
        self.debug = False
        self.renderer = SimpleNamespace(mirror=False)
        self.resets = 0
        self.seen = []

    def reset(self):
        self.resets += 1

    def step(self, packet, fps):
        i = packet.frame_id
        self.seen.append((i, self.debug, self.renderer.mirror))
        overlay = "drawn" if i >= self.drawn_from else "no solution"
        metrics = FrameMetrics(
            i, packet.timestamp, "READ", 1, 2, None, 3, i == 0, overlay, 9, None, 0
        )
        return Step(packet.bgr, metrics, None)


def stream(count):
    for i in range(count):
        yield FramePacket(i, i / 10, np.full((60, 80, 3), i, np.uint8))


@pytest.fixture
def keys(monkeypatch):
    """Replace the window. Assign the keys to return, one per call."""
    pressed = []
    monkeypatch.setattr(cv2, "imshow", lambda *a: None)
    monkeypatch.setattr(cli, "wait_key", lambda delay: pressed.pop(0) if pressed else "")
    return pressed


def test_measurements_and_summary(tmp_path):
    path = tmp_path / "a" / "frames.csv"
    summary = cli.run(FakeController(), stream(5), path, tmp_path, headless=True)
    rows = list(csv.DictReader(path.open()))
    assert len(rows) == summary.frames == 5
    assert rows[0]["search_ms"] == "" and float(rows[0]["total_ms"]) >= 0
    assert (summary.detections, summary.drawn) == (1, 3)
    assert summary.first_overlay_s == pytest.approx(0.2) and summary.median_fps > 0


def test_keys_control_the_application(tmp_path, keys):
    keys[:] = ["d", "m", "r", "s", "q"]
    controller = FakeController()
    summary = cli.run(controller, stream(50), tmp_path / "f.csv", tmp_path / "shots")
    assert summary.frames == 5 and controller.resets == 1
    assert controller.seen[1][1:] == (True, False) and controller.seen[2][1:] == (True, True)
    (shot,) = (tmp_path / "shots").iterdir()
    assert (cv2.imread(str(shot)) == 3).all()  # raw frame number 3


def test_pause_stops_reading_until_resumed_or_quit(tmp_path, keys):
    keys[:] = ["p", "", "d", "p", "", "p", "q"]
    controller = FakeController()
    summary = cli.run(controller, stream(50), tmp_path / "f.csv", tmp_path)
    assert summary.frames == 3 and not controller.debug and not keys


def test_limit_stops_the_run(tmp_path):
    summary = cli.run(
        FakeController(), stream(50), tmp_path / "f.csv", tmp_path, headless=True, limit=4
    )
    assert summary.frames == 4


def test_images_are_held_but_video_is_not(tmp_path, monkeypatch):
    ticks = iter(np.arange(0, 100, 0.5))
    monkeypatch.setattr(cli, "perf_counter", lambda: next(ticks))
    for value in (10, 20):
        cv2.imwrite(str(tmp_path / f"{value}.png"), np.full((20, 20, 3), value, np.uint8))
    got = list(cli.packets(VideoSource(tmp_path), hold_s=2))
    assert [p.frame_id for p in got] == list(range(len(got)))
    values = [int(p.bgr[0, 0, 0]) for p in got]
    assert values == sorted(values) and values.count(10) > 1 and values.count(20) > 1
    video = SimpleNamespace(files=None, read=iter([*stream(3), None]).__next__)
    assert len(list(cli.packets(video, hold_s=2))) == 3


class FakeCamera:
    """Like many webcams: 720p exists only as MJPG."""

    def __init__(self, width, mjpg=True):
        self.size, self.supported, self.format, self.calls = width, mjpg, None, 0

    def get(self, prop):
        return self.size

    def set(self, prop, value):
        self.calls += 1
        if prop == cv2.CAP_PROP_FOURCC:
            self.format = int(value)
        elif prop == cv2.CAP_PROP_FRAME_WIDTH and self.supported:
            if self.format == cv2.VideoWriter_fourcc(*"MJPG"):
                self.size = value


def test_small_camera_images_are_requested_again_as_mjpg():
    camera = FakeCamera(640)
    cli.request_720p(SimpleNamespace(camera=True, capture=camera))
    assert camera.size == 1280
    good = FakeCamera(1280)
    cli.request_720p(SimpleNamespace(camera=True, capture=good))
    cli.request_720p(SimpleNamespace(camera=False, capture=good))
    cli.request_720p(SimpleNamespace(camera=False, capture=None))
    assert good.calls == 0
    old = FakeCamera(640, mjpg=False)
    cli.request_720p(SimpleNamespace(camera=True, capture=old))
    assert old.size == 640


class SlowCamera:
    """Delivers numbered frames when the test releases them."""

    camera, files = True, None

    def __init__(self, count=100, error=None):
        self.next, self.count, self.error, self.closed = 0, count, error, False
        self.allowed = Semaphore(0)

    def read(self):
        self.allowed.acquire()
        if self.next == self.count:
            if self.error:
                raise self.error
            return None
        self.next += 1
        return FramePacket(self.next, self.next / 30, np.zeros((4, 4, 3), np.uint8))

    def close(self):
        self.closed = True


def wait_until(condition):
    end = monotonic() + 5
    while not condition():
        assert monotonic() < end
        sleep(0.001)


def test_camera_thread_returns_the_newest_frame_once():
    camera = SlowCamera()
    newest = cli.NewestFrame(camera)
    camera.allowed.release(5)
    wait_until(lambda: newest._packet is not None and newest._packet.frame_id == 5)
    assert newest.read().frame_id == 5
    camera.allowed.release()
    assert newest.read().frame_id == 6  # waits instead of returning frame 5 again
    camera.allowed.release()
    newest.close()
    assert camera.closed and not newest._thread.is_alive()


def test_camera_thread_reports_the_end_errors_and_silence():
    ended = cli.NewestFrame(SlowCamera(count=0))
    ended._source.allowed.release()
    assert ended.read() is None
    broken = cli.NewestFrame(SlowCamera(count=0, error=OSError("Camera read failed")))
    broken._source.allowed.release()
    with pytest.raises(OSError, match="read failed"):
        broken.read()
    silent = cli.NewestFrame(SlowCamera(), timeout_s=0.01)
    with pytest.raises(OSError, match="no frames"):
        silent.read()


def test_files_are_shown_at_a_steady_rate(tmp_path, monkeypatch):
    clock = [0.0]

    def pause(seconds):
        clock[0] += seconds

    monkeypatch.setattr(cli, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(cli, "sleep", pause)
    cv2.imwrite(str(tmp_path / "a.png"), np.zeros((20, 20, 3), np.uint8))
    source = VideoSource(tmp_path)
    times = [clock[0] for _ in cli.packets(source, hold_s=1, rate=10)]
    assert 9 <= len(times) <= 12 and np.allclose(np.diff(times), 0.1)
    # A slow computer is not asked to catch up afterwards.
    late = cli.packets(
        SimpleNamespace(files=None, camera=False, read=iter([*stream(5)]).__next__), 1, 10
    )
    next(late)
    clock[0] += 5
    marks = [clock[0] for _ in zip(range(3), late)]
    assert np.diff(marks).min() > 0.05


def test_source_is_a_camera_number_or_a_path():
    parse = cli.build_parser().parse_args
    assert parse([]).source == 0 and parse(["--source", "2"]).source == 2
    assert parse(["--source", "a/b.mp4"]).source == "a/b.mp4"


@pytest.mark.parametrize(
    "arguments, message",
    [
        (["--source", "missing.mp4"], "missing.mp4"),
        (["--words", "missing.txt"], "missing.txt"),
        (["--hold", "0"], "positive"),
        (["--limit", "0"], "positive"),
    ],
)
def test_bad_arguments_give_a_clear_message(arguments, message, monkeypatch, tmp_path, capsys):
    words = tmp_path / "words.txt"
    words.write_text("ONE\nTWO\nSIX\nTEN\nCAT\n")
    monkeypatch.setattr(cli, "load_builder", lambda: None)
    with pytest.raises(SystemExit) as stop:
        cli.main(["--words", str(words), "--headless", *arguments])
    assert stop.value.code == 2 and message in capsys.readouterr().err


def test_missing_team_modules_are_explained(monkeypatch, capsys):
    def missing():
        raise ModuleNotFoundError("No module named 'x'")

    monkeypatch.setattr(cli, "load_builder", missing)
    with pytest.raises(SystemExit):
        cli.main(["--headless"])
    assert "T2, T3 and T4" in capsys.readouterr().err


def test_camera_is_read_in_its_thread_and_released(monkeypatch, tmp_path, caplog):
    class SteadyCamera(SlowCamera):
        def read(self):
            sleep(0.002)
            self.allowed.release()
            return super().read()

    camera = SteadyCamera(count=100000)
    camera.capture = FakeCamera(640)
    monkeypatch.setattr(cli, "VideoSource", lambda source, backend: camera)
    controller = FakeController()
    monkeypatch.setattr(cli, "load_builder", lambda: lambda *a, **k: controller)
    cli.main(["--headless", "--limit", "5", "--output", str(tmp_path)])
    assert len(controller.seen) == 5 and camera.closed and camera.capture.size == 1280
    (path,) = tmp_path.iterdir()
    assert len(path.read_text().splitlines()) == 6


def test_disconnected_camera_ends_with_a_message(monkeypatch, tmp_path, capsys):
    cv2.imwrite(str(tmp_path / "a.png"), np.zeros((20, 20, 3), np.uint8))

    def lost(*args, **options):
        raise OSError("Camera read failed")

    monkeypatch.setattr(cli, "load_builder", lambda: lambda *a, **k: FakeController())
    monkeypatch.setattr(cli, "run", lost)
    with pytest.raises(SystemExit) as stop:
        cli.main(["--headless", "--source", str(tmp_path), "--output", str(tmp_path)])
    assert stop.value.code == 1 and "Camera read failed" in capsys.readouterr().err


def test_input_mirror_corrects_pixels_without_changing_original_or_display():
    frame = np.zeros((16, 24, 3), np.uint8)
    frame[3:9, 2:6] = (10, 80, 200)
    mirrored = cv2.flip(frame, 1)
    original = mirrored.copy()
    source = SimpleNamespace(
        files=None, camera=True, read=iter([FramePacket(17, 1.25, mirrored), None]).__next__
    )
    (packet,) = cli.packets(source, hold_s=1, input_mirrored=True)
    assert np.array_equal(packet.bgr, frame)
    assert packet.timestamp == 1.25
    assert np.array_equal(mirrored, original)
    args = cli.build_parser().parse_args(["--input-mirrored"])
    assert args.input_mirrored and not args.mirror


def test_input_mirror_is_forwarded_to_real_video_loop(tmp_path, monkeypatch):
    frame = np.zeros((30, 50, 3), np.uint8)
    frame[:, :8] = (90, 150, 200)
    folder = tmp_path / "frames"
    folder.mkdir()
    cv2.imwrite(str(folder / "a.png"), cv2.flip(frame, 1))

    class PixelController(FakeController):
        def step(self, packet, fps):
            assert np.array_equal(packet.bgr, frame)
            assert not self.renderer.mirror
            return super().step(packet, fps)

    monkeypatch.setattr(cli, "load_builder", lambda: lambda *a, **k: PixelController())
    cli.main(
        [
            "--headless",
            "--source",
            str(folder),
            "--input-mirrored",
            "--limit",
            "2",
            "--output",
            str(tmp_path / "results"),
        ]
    )
