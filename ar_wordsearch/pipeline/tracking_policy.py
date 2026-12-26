"""Frame-based scheduling of expensive work; does not execute other modules."""

from dataclasses import dataclass

from ar_wordsearch.tracking.config import PolicyConfig

from .state import StateInput, TrackingState, transition


@dataclass(frozen=True)
class WorkRequest:
    detect: bool
    track: bool
    read: bool
    probe_identity: bool


class TrackingPolicy:
    """Separates per-frame scheduling from CV results and state transitions."""

    def __init__(self, config: PolicyConfig | None = None) -> None:
        self.config = config or PolicyConfig()
        self.reset()

    def reset(self) -> None:
        self.state = TrackingState.SEARCH
        self.frames = 0
        self.detections = 0
        self._last_detection: int | None = None
        self._last_probe: int | None = None

    def request(self, frame_id: int, *, needs_refresh: bool = False) -> WorkRequest:
        """Call once per increasing frame; record actual work with record_detection/probe."""
        if frame_id < 0:
            raise ValueError("Frame id must be nonnegative")
        cfg = self.config
        since = frame_id - self._last_detection if self._last_detection is not None else None
        search = self.state is TrackingState.SEARCH
        lost = self.state is TrackingState.LOST
        if search:
            detect = since is None or since >= cfg.retry_interval
        elif lost:
            detect = False
        else:
            interval = cfg.quality_refresh_interval if needs_refresh else cfg.refresh_interval
            detect = since is None or since >= interval
        tracking = not (search or lost)
        probe_due = (
            self._last_probe is None or frame_id - self._last_probe >= cfg.identity_probe_interval
        )
        return WorkRequest(
            detect=detect,
            track=tracking,
            read=self.state is TrackingState.READ,
            probe_identity=tracking and probe_due,
        )

    def can_retry_detection(self, frame_id: int) -> bool:
        """Bound recovery work even when optical flow fails repeatedly."""
        return self._last_detection is None or (
            frame_id - self._last_detection >= self.config.retry_interval
        )

    def detected_on(self, frame_id: int) -> bool:
        """Report actual detector invocations, including emergency recovery."""
        return self._last_detection == frame_id

    def record_detection(self, frame_id: int) -> None:
        if self._last_detection == frame_id:
            raise ValueError("Detection already recorded for this frame")
        self._last_detection = frame_id
        self.detections += 1

    def record_probe(self, frame_id: int) -> None:
        self._last_probe = frame_id

    def observe(self, event: StateInput) -> TrackingState:
        self.frames += 1
        self.state = transition(self.state, event)
        return self.state

    @property
    def detection_ratio(self) -> float:
        return self.detections / self.frames if self.frames else 0.0
