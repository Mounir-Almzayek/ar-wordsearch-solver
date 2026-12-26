"""Command line, video loop, window and measurement file of the application."""

import argparse
import csv
import logging
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path
from threading import Condition, Thread
from time import perf_counter, sleep

import cv2

from ar_wordsearch.metrics.timing import FrameRates
from ar_wordsearch.pipeline.controller import MAX_FRAME, Controller, FrameMetrics
from ar_wordsearch.search.solver import load_words
from ar_wordsearch.video.source import FramePacket, VideoSource

TITLE = "AR Word Search | p pause   r reset   d debug   m mirror   s snapshot   q quit"
FILE_RATE = 30.0
BACKENDS = {"any": cv2.CAP_ANY, "dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "v4l2": cv2.CAP_V4L2}


@dataclass
class Summary:
    """Session totals for the console and the report."""

    frames: int = 0
    detections: int = 0
    drawn: int = 0
    first_overlay_s: float | None = None
    median_fps: float = 0.0


def parse_source(value: str) -> int | str:
    """A plain number is a camera index, anything else is a path."""
    return int(value) if value.isdecimal() else value


def request_720p(source: VideoSource) -> None:
    """Many webcams deliver 720p only as MJPG, and fall back to 640x480 when it is not asked."""
    capture = source.capture
    if not source.camera or capture is None:
        return
    if capture.get(cv2.CAP_PROP_FRAME_WIDTH) >= MAX_FRAME[0]:
        return
    capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, MAX_FRAME[0])
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, MAX_FRAME[1])


class NewestFrame:
    """Reads a camera in its own thread and hands out only the newest frame.

    Waiting for the camera and decoding its images then happen while the previous frame is
    processed. Frames that arrive faster than they are processed are skipped, so the video
    does not lag behind.
    """

    def __init__(self, source: VideoSource, timeout_s: float = 10.0) -> None:
        self.files = None
        self.camera = True
        self._source = source
        self._timeout = timeout_s
        self._changed = Condition()
        self._packet: FramePacket | None = None
        self._error: Exception | None = None
        self._running = True
        self._thread = Thread(target=self._work, name="camera", daemon=True)
        self._thread.start()

    def _work(self) -> None:
        while self._running:
            packet = error = None
            try:
                packet = self._source.read()
            except (OSError, RuntimeError) as exc:  # raised again in the video loop
                error = exc
            with self._changed:
                self._packet, self._error = packet, error
                self._running = self._running and packet is not None
                self._changed.notify()

    def read(self) -> FramePacket | None:
        """Wait for a frame that was not returned before. None at the end of the source."""
        with self._changed:
            ready = self._changed.wait_for(
                lambda: self._packet is not None or not self._running, self._timeout
            )
            if self._error is not None:
                raise self._error
            if not ready:
                raise OSError("The camera delivers no frames")
            packet, self._packet = self._packet, None
            return packet

    def close(self) -> None:
        """Stop reading, then release the camera."""
        self._running = False
        self._thread.join(self._timeout)
        self._source.close()


def packets(
    source: VideoSource | NewestFrame,
    hold_s: float,
    rate: float = 0.0,
    *,
    input_mirrored: bool = False,
) -> Iterator[FramePacket]:
    """Read until the end. Still images are repeated, since tracking needs several frames.

    rate limits files to that many frames per second. Without a limit the video loop
    would compete with the background reader for processor time. Explicit input mirroring
    corrects reflected source pixels before the controller; display mirroring stays independent.
    """
    count = 0
    due = perf_counter()

    def wait() -> None:
        nonlocal due
        if rate and not source.camera:
            sleep(max(0.0, due - perf_counter()))
            due = max(due, perf_counter()) + 1 / rate

    while (packet := source.read()) is not None:
        start = perf_counter()
        wait()
        frame = cv2.flip(packet.bgr, 1) if input_mirrored else packet.bgr
        yield FramePacket(count, packet.timestamp, frame)
        count += 1
        while source.files is not None and perf_counter() - start < hold_s:
            wait()
            yield FramePacket(count, perf_counter(), frame)
            count += 1


def save_snapshot(packet: FramePacket, folder: Path) -> Path:
    """Save the input-normalized frame, without any drawing."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"app_{datetime.now():%Y%m%d_%H%M%S_%f}.png"
    if not cv2.imwrite(str(path), packet.bgr):
        raise OSError(f"Cannot write {path}")
    logging.info("Saved %s", path)
    return path


def wait_key(delay: int) -> str:
    """Return the pressed key. Closing the window or pressing Esc counts as q."""
    key = cv2.waitKey(delay) & 255
    if key == 27 or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
        return "q"
    return chr(key) if key != 255 else ""


def run(
    controller: Controller,
    stream: Iterator[FramePacket],
    metrics_path: Path,
    snapshots: Path,
    *,
    headless: bool = False,
    limit: int | None = None,
) -> Summary:
    """Process frames until the end, the limit or q. Pauses do not count as frame time."""
    rates = FrameRates()
    summary = Summary()
    began = None
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8", newline="") as file:
        columns = [*(field.name for field in fields(FrameMetrics)), "display_ms", "total_ms"]
        writer = csv.DictWriter(file, columns)
        writer.writeheader()
        while limit is None or summary.frames < limit:
            start = perf_counter()
            packet = next(stream, None)
            if packet is None:
                break
            began = packet.timestamp if began is None else began
            step = controller.step(packet, rates.rolling or None)
            key, shown = "", perf_counter()
            if not headless:
                cv2.imshow(TITLE, step.image)
                key = wait_key(1)
            end = perf_counter()
            rates.add((end - start) * 1000)
            row = asdict(step.metrics)
            row.update(display_ms=(end - shown) * 1000, total_ms=(end - start) * 1000)
            writer.writerow({k: round(v, 3) if type(v) is float else v for k, v in row.items()})
            summary.frames += 1
            summary.detections += step.metrics.detection_ran
            if step.metrics.overlay == "drawn":
                summary.drawn += 1
                if summary.first_overlay_s is None:
                    summary.first_overlay_s = packet.timestamp - began
            if key == "p":
                while (key := wait_key(30)) not in ("p", "q"):
                    pass
            if key == "q":
                break
            if key == "r":
                controller.reset()
            elif key == "d":
                controller.debug = not controller.debug
            elif key == "m":
                controller.renderer.mirror = not controller.renderer.mirror
            elif key == "s":
                save_snapshot(packet, snapshots)
    summary.median_fps = rates.median
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m ar_wordsearch", description=__doc__)
    parser.add_argument(
        "--source", type=parse_source, default=0, help="camera index, video file or image folder"
    )
    parser.add_argument(
        "--words", type=Path, default=Path("data/words.txt"), help="text file with 5 to 10 words"
    )
    parser.add_argument("--mirror", action="store_true", help="flip the displayed video")
    parser.add_argument(
        "--input-mirrored",
        action="store_true",
        help="correct an already horizontally mirrored camera or video before recognition",
    )
    parser.add_argument("--debug", action="store_true", help="show outline, timings and mask")
    parser.add_argument("--backend", choices=BACKENDS, default="any", help="camera driver")
    parser.add_argument("--threshold", choices=("auto", "otsu", "adaptive"), default="auto")
    parser.add_argument("--hold", type=float, default=8.0, help="seconds per image in a folder")
    parser.add_argument("--opencv-threads", type=int, default=1, help="OpenCV worker threads")
    parser.add_argument("--headless", action="store_true", help="measure without a window")
    parser.add_argument("--limit", type=int, help="stop after this many frames")
    parser.add_argument("--output", type=Path, default=Path("results/app"))
    parser.add_argument("--snapshots", type=Path, default=Path("data/snapshots"))
    return parser


def load_builder() -> Callable[..., Controller]:
    """Import the T2–T4 modules only when the application starts."""
    from ar_wordsearch.pipeline.stages import build_controller

    return build_controller


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.opencv_threads < 1:
        parser.error("Expected positive --opencv-threads")
    cv2.setNumThreads(args.opencv_threads)
    if args.hold <= 0 or (args.limit is not None and args.limit < 1):
        parser.error("Expected positive --hold and --limit")
    try:
        build_controller = load_builder()
    except ModuleNotFoundError as exc:
        parser.error(f"{exc}. The application needs the T2, T3 and T4 branches merged.")
    try:
        words = load_words(args.words)
        source = VideoSource(args.source, BACKENDS[args.backend])
        request_720p(source)
        if source.camera:
            source = NewestFrame(source)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    path = args.output / f"frames_{datetime.now():%Y%m%d_%H%M%S_%f}.csv"
    executor = ThreadPoolExecutor(1, thread_name_prefix="reader")
    try:
        controller = build_controller(words, executor, threshold=args.threshold, mirror=args.mirror)
        controller.debug = args.debug
        summary = run(
            controller,
            packets(
                source,
                args.hold,
                0.0 if args.headless else FILE_RATE,
                input_mirrored=args.input_mirrored,
            ),
            path,
            args.snapshots,
            headless=args.headless,
            limit=args.limit,
        )
    except OSError as exc:  # for example a disconnected camera
        parser.exit(1, f"{parser.prog}: {exc}\n")
    finally:
        source.close()
        executor.shutdown(wait=False, cancel_futures=True)
        if not args.headless:
            cv2.destroyAllWindows()
    if not summary.frames:
        return
    logging.info(
        "%d frames   median FPS %.1f   detection on %.1f%%   overlay on %.1f%%   first overlay %s",
        summary.frames,
        summary.median_fps,
        100 * summary.detections / summary.frames,
        100 * summary.drawn / summary.frames,
        "never" if summary.first_overlay_s is None else f"after {summary.first_overlay_s:.1f} s",
    )
    logging.info("Measurements: %s", path)
