"""T1 capture adapters. No display or controller state."""

import logging
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from numpy.typing import NDArray

Image = NDArray[np.uint8]
IMAGE_TYPES = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
CAMERA_SIZE = (1280, 720)


@dataclass(frozen=True)
class FramePacket:
    """Original unmirrored BGR uint8[H,W,3], 0..255. Treat as read-only."""

    frame_id: int
    timestamp: float
    bgr: Image


class VideoSource:
    """Read a camera index, video path or flat image directory. Always close after use."""

    def __init__(self, source: int | str | Path, backend: int = cv2.CAP_ANY):
        self.camera = isinstance(source, int)
        self.capture: cv2.VideoCapture | None = None
        self.files = None
        self.count = 0
        self.closed = False
        if isinstance(source, int):
            if source < 0:
                raise ValueError("Camera index must be nonnegative")
            self.capture = cv2.VideoCapture(source, backend)
        else:
            path = Path(source)
            if path.is_dir():
                files = sorted(
                    p for p in path.iterdir() if p.suffix.lower() in IMAGE_TYPES and p.is_file()
                )
                if not files:
                    raise ValueError(f"No images in {path}")
                self.files = iter(files)
                return
            if not path.is_file():
                raise FileNotFoundError(path)
            self.capture = cv2.VideoCapture(str(path))

        if not self.capture.isOpened():
            self.close()
            raise OSError(f"Cannot open {source}. Check camera index, permissions or video codec.")
        if self.camera:
            try:
                self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_SIZE[0])
                self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_SIZE[1])
            except cv2.error:
                self.close()
                raise

    def read(self) -> FramePacket | None:
        """Return next decoded frame, None at EOF. A disconnected camera is an error."""
        if self.closed:
            raise RuntimeError("Source already closed")
        if self.files is not None:
            for path in self.files:
                try:
                    frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
                except cv2.error as exc:
                    logging.warning("Cannot decode %s: %s", path, exc)
                    continue
                if frame is not None:
                    break
                logging.warning("Skipping unreadable image %s", path)
            else:
                if not self.count:
                    raise OSError("No decodable images in directory")
                return None
        else:
            assert self.capture is not None
            ok, frame = self.capture.read()
            if not ok or frame is None or not frame.size:
                if self.camera:
                    raise OSError("Camera read failed. Check DroidCam connection and camera index.")
                if not self.count:
                    raise OSError("Video contains no decodable frames")
                return None
        packet = FramePacket(self.count, perf_counter(), frame)
        self.count += 1
        if self.count == 1:
            height, width = frame.shape[:2]
            logging.info(
                "Actual frame %dx%d%s",
                width,
                height,
                " (requested 1280x720)" if self.camera else "",
            )
        return packet

    def close(self) -> None:
        """Release once, including on early exit."""
        if self.capture is not None and not self.closed:
            self.capture.release()
        self.closed = True
