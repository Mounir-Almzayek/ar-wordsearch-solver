"""Frame-duration statistics for T1."""

from collections import deque
from statistics import median


class FrameRates:
    """Smoothed live rate and median of individual frame rates over a run."""

    def __init__(self, window: int = 30):
        if window < 1:
            raise ValueError("Expected positive window size")
        self.recent: deque[float] = deque(maxlen=window)
        self.samples: list[float] = []

    def add(self, total_ms: float) -> float:
        """Record one active frame and return its instantaneous FPS."""
        if total_ms <= 0:
            raise ValueError("Expected positive frame time")
        fps = 1000 / total_ms
        self.recent.append(total_ms)
        self.samples.append(fps)
        return fps

    @property
    def rolling(self) -> float:
        return 1000 * len(self.recent) / sum(self.recent) if self.recent else 0.0

    @property
    def median(self) -> float:
        return median(self.samples) if self.samples else 0.0
