"""Letter reading outside the video loop, so that slow recognition cannot freeze the display."""

from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import Executor, Future
from dataclasses import dataclass
from time import perf_counter
from typing import Generic, TypeVar

import numpy as np

Raw = TypeVar("Raw")
Reading = TypeVar("Reading")


@dataclass(frozen=True)
class DeliveryConfig:
    """minimum: readings to fuse at first. window: readings to remember.

    repeats: consecutive calls that get the fused result. The session needs enough of them
    to complete a vote and then to confirm that a page was replaced.
    """

    minimum: int = 3
    window: int = 7
    repeats: int = 5
    max_age_s: float = 10.0

    def __post_init__(self) -> None:
        if not 1 <= self.minimum <= self.window or self.repeats < 1 or self.max_age_s <= 0:
            raise ValueError("Invalid delivery settings")


@dataclass(frozen=True)
class _Item(Generic[Raw]):
    grid: np.ndarray
    time: float
    reading: Raw


class BackgroundReader(Generic[Raw, Reading]):
    """Reader callback that returns at once, with an empty reading while it has no news.

    One reading takes many frames, but the session's voter only remembers its last few calls,
    so single readings would be forgotten before enough votes exist. This class collects at
    least `minimum` readings of different frames, fuses them, and then repeats the fused
    result for `repeats` calls. The evidence still comes from at least `minimum` frames.

    Readings that are old, or whose image no longer matches the page, are dropped.
    """

    def __init__(
        self,
        read: Callable[[np.ndarray], Raw | None],
        fuse: Callable[[np.ndarray, Sequence[Raw]], Reading],
        empty: Callable[[np.ndarray], Reading],
        same_page: Callable[[np.ndarray, np.ndarray], bool],
        executor: Executor,
        config: DeliveryConfig = DeliveryConfig(),
        clock: Callable[[], float] = perf_counter,
    ) -> None:
        self._read = read
        self._fuse = fuse
        self._empty = empty
        self._same_page = same_page
        self._executor = executor
        self._config = config
        self._clock = clock
        self.completed = 0
        self.reset()

    def reset(self) -> None:
        """Forget all readings. A running job finishes, but its result is ignored."""
        self._job: Future | None = None
        self._source: tuple[np.ndarray, float] | None = None
        self._recent: deque[_Item] = deque(maxlen=self._config.window)
        self.fused: Reading | None = None  # latest result, also after its delivery
        self.fusions = 0
        self._left = 0  # calls that still get the fused result

    def _collect(self) -> bool:
        """Store a finished reading. Recognition errors are raised here."""
        if self._job is None or not self._job.done():
            return False
        reading = self._job.result()
        self._job = None
        self.completed += 1
        if reading is not None:
            self._recent.append(_Item(*self._source, reading))
        return reading is not None

    def _discard(self, grid: np.ndarray) -> None:
        oldest = self._clock() - self._config.max_age_s
        kept = [i for i in self._recent if i.time >= oldest and self._same_page(i.grid, grid)]
        if len(kept) < len(self._recent):
            self._recent = deque(kept, self._config.window)
            self._left = 0

    def feed(self, grid: np.ndarray) -> None:
        """Give the rectified grid of this frame. It is copied before the worker uses it."""
        fresh = self._collect()
        self._discard(grid)
        if self._job is None:
            self._source = grid.copy(), self._clock()
            self._job = self._executor.submit(self._read, self._source[0])
        if fresh and len(self._recent) >= self._config.minimum:
            self.fused = self._fuse(grid, [item.reading for item in self._recent])
            self.fusions += 1
            self._left = self._config.repeats

    def __call__(self, grid: np.ndarray) -> Reading:
        """Feed the grid, then return the fused reading or an empty one."""
        self.feed(grid)
        if self._left:
            self._left -= 1
            return self.fused
        return self._empty(grid)
