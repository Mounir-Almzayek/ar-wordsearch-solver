from concurrent.futures import Future

import numpy as np
import pytest

from ar_wordsearch.pipeline.background import BackgroundReader, DeliveryConfig


class ManualExecutor:
    """Jobs finish only when the test says so."""

    def __init__(self):
        self.jobs = []

    def submit(self, function, *args):
        future = Future()
        self.jobs.append((future, function, args))
        return future

    def finish(self):
        future, function, args = self.jobs[-1]
        try:
            future.set_result(function(*args))
        except ValueError as exc:
            future.set_exception(exc)


class Setup:
    """Pages are constant images and a reading is (page value, reading number)."""

    def __init__(self, read=None, **config):
        self.executor, self.time, self.count, self.track = ManualExecutor(), 0.0, 0, 1
        self.reader = BackgroundReader(
            read or self.read,
            tuple,
            lambda grid: None,
            lambda a, b: a[0] == b[0],
            self.executor,
            DeliveryConfig(**config),
            track=lambda: self.track,
            clock=lambda: self.time,
        )

    def read(self, grid, track):
        self.count += 1
        return int(grid[0, 0]), self.count

    def call(self, page=1):
        return self.reader(np.full((8, 8), page, np.uint8))

    def read_once(self, page=1):
        """Finish the running job and return what the next call delivers."""
        self.executor.finish()
        return self.call(page)


def test_calls_never_wait_and_only_one_job_runs():
    s = Setup()
    assert [s.call() for _ in range(20)] == [None] * 20
    assert len(s.executor.jobs) == 1


def test_result_needs_several_readings_and_is_then_repeated():
    s = Setup(minimum=3, repeats=5)
    s.call()
    assert s.read_once() is None and s.read_once() is None
    fused = s.read_once()
    assert fused == ((1, 1), (1, 2), (1, 3))
    assert [s.call() for _ in range(6)] == [fused] * 4 + [None] * 2
    assert s.read_once() == (*fused, (1, 4))


def test_feeding_keeps_reading_without_using_up_the_delivery():
    s = Setup(minimum=1, repeats=2)
    page = np.full((8, 8), 1, np.uint8)
    s.reader.feed(page)
    assert s.reader.fused is None and s.reader.fusions == 0
    s.executor.finish()
    s.reader.feed(page)
    s.reader.feed(page)
    assert s.reader.fused == ((1, 1),) and s.reader.fusions == 1
    assert [s.call(), s.call(), s.call()] == [((1, 1),), ((1, 1),), None]


def test_memory_is_limited_to_the_window():
    s = Setup(minimum=2, window=3, repeats=1)
    s.call()
    for _ in range(5):
        last = s.read_once()
    assert last == ((1, 3), (1, 4), (1, 5))


def test_other_letters_replace_all_older_readings():
    s = Setup(minimum=2, repeats=1)
    s.call()
    s.read_once()
    assert s.read_once(page=2) == ((1, 1), (1, 2))
    assert s.read_once(page=2) is None  # one reading of page 2 is not enough
    assert s.read_once(page=2) == ((2, 3), (2, 4))


def test_nothing_read_before_a_loss_is_delivered_after_it():
    s = Setup(minimum=2, repeats=5)
    s.call()
    s.read_once()
    assert s.read_once() == ((1, 1), (1, 2))
    s.track = 2  # the page was lost and something was found again
    assert s.call() is None
    assert s.read_once() is None  # this job had started before the loss
    assert s.reader.completed == 3
    # A new track must accumulate fresh evidence even for a similar page.
    assert s.read_once() is None
    assert s.reader.fused is None
    assert s.read_once() == ((1, 4), (1, 5))


def test_old_readings_expire():
    s = Setup(minimum=2, repeats=1, max_age_s=10)
    s.call()
    s.read_once()
    s.time = 11
    assert s.read_once() is None


def test_reset_ignores_the_running_job():
    s = Setup(minimum=1, repeats=1)
    s.call()
    s.reader.reset()
    s.executor.finish()
    assert s.call() is None
    assert s.read_once() == ((1, 2),)


def test_unclear_readings_are_skipped_and_errors_are_not_hidden():
    s = Setup(read=lambda grid, track: None, minimum=1)
    s.call()
    assert s.read_once() is None and s.reader.completed == 1

    def fail(grid, track):
        raise ValueError("broken template")

    s = Setup(read=fail)
    s.call()
    with pytest.raises(ValueError, match="broken template"):
        s.read_once()


def test_worker_gets_its_own_copy_of_the_grid():
    s = Setup(minimum=1, repeats=1)
    grid = np.full((8, 8), 1, np.uint8)
    s.reader(grid)
    grid[:] = 9
    assert s.read_once() == ((1, 1),)


def test_newest_reading_belongs_to_the_present_track():
    s = Setup(minimum=3)
    s.call()
    s.read_once()
    assert (s.reader.newest, s.reader.readings) == ((1, 1), 1)
    s.track = 2
    s.call()
    assert (s.reader.newest, s.reader.readings) == (None, 0)
    s.read_once()  # had started before the loss
    assert s.reader.newest is None
    s.read_once()
    assert (s.reader.newest, s.reader.readings) == ((1, 3), 1)


@pytest.mark.parametrize(
    "values", [{"minimum": 0}, {"window": 2}, {"repeats": 0}, {"max_age_s": 0}]
)
def test_invalid_settings_are_rejected(values):
    with pytest.raises(ValueError):
        DeliveryConfig(**values)
