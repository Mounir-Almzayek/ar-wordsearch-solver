"""Standalone T1 preview and timing recorder for DroidCam, video or images."""

import argparse
import csv
import logging
from datetime import datetime
from pathlib import Path
from time import perf_counter

import cv2

from ar_wordsearch.metrics.timing import FrameRates
from ar_wordsearch.video.preprocess import FILTERS, THRESHOLDS, Processed, Settings, preprocess
from ar_wordsearch.video.source import FramePacket, Image, VideoSource
from ar_wordsearch.video.watermark import calibrate_watermark

TITLE = "T1 | p pause   s save   d view   r reset FPS   n next   q quit"
VIEWS = ("BGR", "Gray", "Detection", "Ink")


def preview(
    packet: FramePacket,
    data: Processed,
    view: int,
    rates: FrameRates,
    stages: dict[str, float | None],
    paused: bool,
) -> Image:
    """Draw only on a resized display copy. FPS is from completed frames."""
    bgr = data.cleaned_bgr if data.cleaned_bgr is not None else packet.bgr
    plane = (bgr, data.gray_full, data.gray_small, data.binary, packet.bgr)[view]
    label = "Original" if view == len(VIEWS) else VIEWS[view]
    if stages.get("watermark") is not None and view != len(VIEWS):
        label += " (cleaned)" if data.cleaned_bgr is not None else " (no overlay detected)"
    h, w = plane.shape[:2]
    scale = min(1280 / w, 680 / h, 1)
    image = cv2.resize(
        plane, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA
    )
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    canvas = cv2.copyMakeBorder(image, 72, 0, 0, max(0, 800 - image.shape[1]), cv2.BORDER_CONSTANT)
    state = "PAUSED" if paused else "LIVE"
    lines = [
        f"{state}  #{packet.frame_id}  {label} {w}x{h}   FPS {rates.rolling:.1f}   Laplacian {data.quality:.1f}",
        "ms   " + "   ".join(f"{k} {v:.1f}" for k, v in stages.items() if v is not None),
        "p pause/resume   s snapshot   d view   r reset FPS   n step   q/Esc quit",
    ]
    for i, line in enumerate(lines):
        cv2.putText(
            canvas,
            line,
            (8, 19 + 22 * i),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.49,
            (180, 240, 220),
            1,
            cv2.LINE_AA,
        )
    return canvas


def show(
    packet: FramePacket,
    data: Processed,
    view: int,
    rates: FrameRates,
    stages: dict[str, float | None],
    paused: bool,
) -> int:
    """Refresh the preview and pump window events."""
    cv2.imshow(TITLE, preview(packet, data, view, rates, stages, paused))
    return wait_key()


def wait_key(delay: int = 1) -> int:
    """Treat closing the window as a quit request."""
    key = cv2.waitKey(delay) & 255
    return ord("q") if cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1 else key


def snapshot(
    packet: FramePacket, folder: Path, run_id: str, *, cleaned: Image | None = None
) -> Path:
    """Save a lossless raw snapshot, or a separately named corrected copy."""
    folder.mkdir(parents=True, exist_ok=True)
    suffix = "_cleaned" if cleaned is not None else ""
    path = folder / f"{run_id}_{packet.frame_id:06d}{suffix}.png"
    if not cv2.imwrite(str(path), packet.bgr if cleaned is None else cleaned):
        raise OSError(f"Cannot write {path}")
    logging.info("Saved %s", path)
    return path


def run(
    source: VideoSource,
    settings: Settings,
    output: Path,
    snapshots: Path,
    *,
    headless: bool,
    step: bool,
    limit: int | None,
    export_cleaned: bool = False,
) -> None:
    """Record active loop times. Pauses and manual saves are outside the measured loop."""
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    rates = FrameRates()
    view = 0
    paused = step
    writer = None
    try:
        output.mkdir(parents=True, exist_ok=True)
        path = output / f"frames_{run_id}.csv"
        logging.info("Frame metrics: %s", path)
        with path.open("w", encoding="utf-8", newline="") as stream:
            while limit is None or len(rates.samples) < limit:
                start = perf_counter()
                packet = source.read()
                if packet is None:
                    break
                read_ms = (perf_counter() - start) * 1000
                data = preprocess(packet, settings)
                stages = {"read": read_ms, **data.timings_ms, "display": None}
                key = 255
                if not headless:
                    display_start = perf_counter()
                    key = show(packet, data, view, rates, stages, paused)
                    stages["display"] = (perf_counter() - display_start) * 1000
                total = (perf_counter() - start) * 1000
                fps = rates.add(total)
                row = dict(
                    frame_id=packet.frame_id,
                    timestamp=packet.timestamp,
                    width=packet.bgr.shape[1],
                    height=packet.bgr.shape[0],
                    noise_filter=settings.noise_filter,
                    kernel=settings.kernel if settings.noise_filter != "none" else "",
                    threshold=settings.threshold,
                    cell_px=settings.cell_px,
                    clahe=settings.clahe,
                    watermark_removed=data.cleaned_bgr is not None,
                    scale_x=data.scale_x,
                    scale_y=data.scale_y,
                    sharpness=data.quality,
                    total_ms=total,
                    fps=fps,
                    rolling_fps=rates.rolling,
                )
                row.update({f"{k}_ms": "skipped" if v is None else v for k, v in stages.items()})
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                if export_cleaned and data.cleaned_bgr is not None:
                    snapshot(packet, output / "cleaned", run_id, cleaned=data.cleaned_bgr)
                if headless:
                    continue
                while True:
                    if key in (27, ord("q")):
                        return
                    if key == ord("p"):
                        paused = not paused
                    if key == ord("s"):
                        snapshot(packet, snapshots, run_id)
                        if data.cleaned_bgr is not None:
                            snapshot(packet, output / "cleaned", run_id, cleaned=data.cleaned_bgr)
                    if key == ord("d"):
                        view = (view + 1) % (len(VIEWS) + int(settings.watermark is not None))
                    if key == ord("r"):
                        rates.recent.clear()
                    if not paused or key == ord("n"):
                        break
                    if key != 255:
                        key = show(packet, data, view, rates, stages, paused)
                    else:
                        key = wait_key(40)
    finally:
        source.close()
        if not headless:
            cv2.destroyAllWindows()
        if rates.samples:
            logging.info("%d frames | median %.2f FPS", len(rates.samples), rates.median)


def main() -> None:
    """Start the standalone preview."""
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--camera", type=int)
    inputs.add_argument("--video", type=Path)
    inputs.add_argument("--images", type=Path, help="Start paused. Press n for next image.")
    parser.add_argument("--backend", choices=("auto", "dshow", "msmf"), default="auto")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--filter", choices=FILTERS, default="none")
    parser.add_argument("--kernel", type=int, choices=(3, 5), default=3)
    parser.add_argument("--clahe", action="store_true")
    parser.add_argument("--threshold", choices=THRESHOLDS, default="otsu")
    parser.add_argument("--cell-px", type=int, default=30)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path, default=Path("results/t1"))
    parser.add_argument("--snapshots", type=Path, default=Path("data/snapshots"))
    parser.add_argument(
        "--remove-watermark",
        nargs="?",
        const=Path("data/snapshots"),
        type=Path,
        metavar="SAMPLES",
        help="Calibrate from varied raw images (default data/snapshots)",
    )
    parser.add_argument(
        "--export-cleaned",
        action="store_true",
        help="Save corrected copies of input images under OUTPUT/cleaned",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.images and not args.images.is_dir():
        parser.error("--images needs a directory")
    if args.export_cleaned and not (args.images and args.remove_watermark):
        parser.error("--export-cleaned requires --images and --remove-watermark")
    if args.video and not args.video.is_file():
        parser.error("--video needs a file")
    backend = {"auto": cv2.CAP_ANY, "dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF}[args.backend]
    try:
        watermark = None
        if args.remove_watermark is not None:
            logging.info("Calibrating static watermark from %s", args.remove_watermark)
            watermark = calibrate_watermark(args.remove_watermark)
        settings = Settings(
            width=args.width,
            noise_filter=args.filter,
            kernel=args.kernel,
            clahe=args.clahe,
            threshold=args.threshold,
            cell_px=args.cell_px,
            watermark=watermark,
        )
        source = VideoSource(
            args.camera if args.camera is not None else args.video or args.images, backend
        )
        run(
            source,
            settings,
            args.output,
            args.snapshots,
            headless=args.headless,
            step=args.images is not None,
            limit=args.limit,
            export_cleaned=args.export_cleaned,
        )
    except (OSError, ValueError, cv2.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
