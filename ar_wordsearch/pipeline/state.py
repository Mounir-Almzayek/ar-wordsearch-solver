"""Pure state transition rules for the T4 five-state lifecycle."""

from dataclasses import dataclass
from enum import Enum


class TrackingState(str, Enum):
    SEARCH = "SEARCH"
    LOCK = "LOCK"
    READ = "READ"
    TRACK = "TRACK"
    LOST = "LOST"


@dataclass(frozen=True)
class StateInput:
    pose_valid: bool = False
    detection_valid: bool = False
    stable: bool = False
    matrix_ready: bool = False
    identity_suspect: bool = False
    identity_changed: bool = False
    content_changed: bool = False
    reset: bool = False


def transition(state: TrackingState, event: StateInput) -> TrackingState:
    """Apply exactly one transition; invalid pose takes precedence over reading."""
    if event.reset:
        return TrackingState.SEARCH
    if state is TrackingState.LOST:
        return TrackingState.SEARCH
    if state is TrackingState.SEARCH:
        return TrackingState.LOCK if event.detection_valid and event.pose_valid else state
    if not event.pose_valid:
        return TrackingState.LOST
    if event.identity_changed:
        return TrackingState.LOCK
    if state is TrackingState.LOCK:
        return TrackingState.READ if event.stable and not event.identity_suspect else state
    if state is TrackingState.READ:
        if not event.stable or event.identity_suspect:
            return TrackingState.LOCK
        return TrackingState.TRACK if event.matrix_ready else state
    if event.identity_suspect:
        return TrackingState.LOCK
    if event.content_changed:
        return TrackingState.READ if event.stable else TrackingState.LOCK
    return TrackingState.TRACK
