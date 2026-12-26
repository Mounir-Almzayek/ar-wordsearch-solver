"""Bounded temporal voting; no recognition or word-search implementation."""

from collections import deque
from dataclasses import dataclass

import numpy as np

from ar_wordsearch.alphabet import LETTERS


@dataclass(frozen=True)
class VotingConfig:
    window: int = 7
    min_votes: int = 3
    min_share: float = 0.65
    min_margin: float = 0.2
    min_confidence: float = 0.25

    def __post_init__(self) -> None:
        if not 1 <= self.min_votes <= self.window:
            raise ValueError("Invalid voting window")
        if any(not 0 <= x <= 1 for x in (self.min_share, self.min_margin, self.min_confidence)):
            raise ValueError("Invalid voting thresholds")


@dataclass(frozen=True)
class VotingResult:
    """A stable matrix exists only after every cell has independent support."""

    matrix: tuple[tuple[str, ...], ...] | None
    changed: bool
    revision: int
    supported: bool = False


class TemporalVoter:
    """Vote on top-1 observations from a stable, correctly oriented grid.

    Confidence is a normalized heuristic supplied by the recognition adapter.
    Hidden and unknown cells contribute no evidence; never invent a letter.
    """

    def __init__(self, shape: tuple[int, int], config: VotingConfig | None = None) -> None:
        if len(shape) != 2 or any(not 8 <= n <= 16 for n in shape):
            raise ValueError("Expected grid dimensions in 8..16")
        self.shape = shape
        self.config = config or VotingConfig()
        self.reset()

    def reset(self) -> None:
        self._history: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=self.config.window)
        self._committed: tuple[tuple[str, ...], ...] | None = None
        self._revision = 0

    def update(
        self,
        letters: np.ndarray,
        confidence: np.ndarray,
        visible: np.ndarray,
        *,
        stable: bool,
    ) -> VotingResult:
        """Accept observations only when stable; report changes to committed content."""
        if not stable:
            self._history.clear()
            return VotingResult(self._committed, False, self._revision)
        if any(x.shape != self.shape for x in (letters, confidence, visible)):
            raise ValueError("Observation shape mismatch")
        if np.any(~np.isfinite(confidence)) or np.any((confidence < 0) | (confidence > 1)):
            raise ValueError("Confidence must be finite and normalized")
        alphabet = np.array(list(LETTERS))
        known = np.isin(letters, alphabet)
        weights = np.where(
            visible.astype(bool) & known & (confidence >= self.config.min_confidence),
            confidence,
            0.0,
        )
        self._history.append((letters.copy(), weights))
        candidate = self._consensus(alphabet)
        changed = candidate is not None and candidate != self._committed
        if changed:
            self._committed = candidate
            self._revision += 1
        return VotingResult(self._committed, changed, self._revision, candidate is not None)

    def _consensus(self, alphabet: np.ndarray) -> tuple[tuple[str, ...], ...] | None:
        letters = np.stack([item[0] for item in self._history])
        weights = np.stack([item[1] for item in self._history])
        matches = letters[..., None] == alphabet
        scores = (matches * weights[..., None]).sum(axis=0)
        counts = (matches & (weights[..., None] > 0)).sum(axis=0)
        best = scores.argmax(axis=-1)
        best_score = np.take_along_axis(scores, best[..., None], axis=-1)[..., 0]
        best_count = np.take_along_axis(counts, best[..., None], axis=-1)[..., 0]
        second = np.partition(scores, -2, axis=-1)[..., -2]
        total = scores.sum(axis=-1)
        denominator = np.maximum(total, 1e-12)
        cfg = self.config
        accepted = (
            (best_count >= cfg.min_votes)
            & (best_score / denominator >= cfg.min_share)
            & ((best_score - second) / denominator >= cfg.min_margin)
        )
        if not accepted.all():
            return None
        return tuple(tuple(str(char) for char in row) for row in alphabet[best])
