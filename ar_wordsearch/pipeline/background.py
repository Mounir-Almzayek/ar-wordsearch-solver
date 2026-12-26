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
    time: float
    reading: Raw


class BackgroundReader(Generic[Raw, Reading]):
    """Reader callback that returns at once, with an empty reading while it has no news.

    One reading takes several frames, but the session's voter only remembers its last few
    calls, so single readings would be forgotten before enough votes exist. This class
    collects at least `minimum` readings of different frames, fuses them, and then repeats the
    fused result for `repeats` calls. The evidence still comes from at least `minimum` frames.

    Pages are told apart by their letters. Images are no safe test: two different puzzles
    looked more alike than one sheet before and after bending. Therefore an older reading is
    only used together with a new one that has mostly the same letters. `track` changes when
    the page was lost in between. Nothing read before that is handed over afterwards.
    """

    def __init__(
        self,
        read: Callable[[np.ndarray, int], Raw | None],
        fuse: Callable[[Sequence[Raw]], Reading],
        empty: Callable[[np.ndarray], Reading],
        same_letters: Callable[[Raw, Raw], bool],
        executor: Executor,
        config: DeliveryConfig = DeliveryConfig(),
        track: Callable[[], int] = lambda: 0,
        clock: Callable[[], float] = perf_counter,
    ) -> None:
        self._read = read
        self._fuse = fuse
        self._empty = empty
        self._same_letters = same_letters
        self._executor = executor
        self._config = config
        self._track = track
        self._clock = clock
        self.completed = 0
        self.reset()

    def reset(self) -> None:
        """Forget all readings. A running job finishes, but its result is ignored."""
        self._job: Future | None = None
        self._job_track = self._job_time = 0.0
        self._recent: deque[_Item] = deque(maxlen=self._config.window)
        self.fused: Reading | None = None  # latest result, also after its delivery
        self.fusions = 0
        self.newest: Raw | None = None  # latest single reading of the present track
        self.readings = 0  # of the present track
        self._current = self._track()
        self._left = 0  # calls that still get the fused result

    def _collect(self) -> bool:
        """Store a finished reading. Recognition errors are raised here."""
        if self._job is None or not self._job.done():
            return False
        reading = self._job.result()
        self._job = None
        self.completed += 1
        if reading is None or self._job_track != self._current:
            return False
        self.newest = reading
        self.readings += 1
        oldest = self._clock() - self._config.max_age_s
        kept = [
            item
            for item in self._recent
            if item.time >= oldest and self._same_letters(item.reading, reading)
        ]
        self._recent = deque([*kept, _Item(self._job_time, reading)], self._config.window)
        return True

    def feed(self, grid: np.ndarray) -> None:
        """Give the rectified grid of this frame. It is copied before the worker uses it."""
        if self._track() != self._current:
            self._current = self._track()
            self._left = 0
            self.newest, self.readings = None, 0
            self._recent.clear()
            self.fused = None
            reset_fusion = getattr(self._fuse, "reset", None)
            if callable(reset_fusion):
                reset_fusion()
        fresh = self._collect()
        if self._job is None:
            self._job_track, self._job_time = self._current, self._clock()
            self._job = self._executor.submit(self._read, grid.copy(), self._current)
        if fresh and len(self._recent) >= self._config.minimum:
            self.fused = self._fuse([item.reading for item in self._recent])
            self.fusions += 1
            self._left = self._config.repeats

    def __call__(self, grid: np.ndarray) -> Reading:
        """Feed the grid, then return the fused reading or an empty one."""
        self.feed(grid)
        if self._left:
            self._left -= 1
            return self.fused
        return self._empty(grid)
