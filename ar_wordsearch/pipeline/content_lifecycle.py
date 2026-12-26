"""T4-owned content version and visibility guard; does not store or solve word results."""

from dataclasses import dataclass

from ar_wordsearch.tracking.identity import IdentityStatus

LetterMatrix = tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class ContentVersion:
    puzzle_id: int
    revision: int


class ContentLifecycle:
    """Issue a version only for accepted content; invalidate old versions on swap.

    The integration owner stores rendered solutions with this version. Geometry
    and recognition remain external. A lost or suspected identity cannot render.
    """

    def __init__(self) -> None:
        self._puzzle_id = 0
        self.reset()

    def reset(self) -> None:
        self._puzzle_id += 1
        self._revision = 0
        self._matrix: LetterMatrix | None = None
        self._blocked = True

    @property
    def puzzle_id(self) -> int:
        return self._puzzle_id

    @property
    def version(self) -> ContentVersion | None:
        if self._matrix is None:
            return None
        return ContentVersion(self._puzzle_id, self._revision)

    def mark_lost(self) -> None:
        """A re-detected pose is insufficient until identity is checked again."""
        self._blocked = True

    def observe_identity(self, status: IdentityStatus) -> bool:
        """Return True when the caller must reset its voter and reference."""
        if status is IdentityStatus.CHANGED:
            self.reset()
            return True
        if status is IdentityStatus.SUSPECT:
            self._blocked = True
        elif status is IdentityStatus.SAME and self._matrix is not None:
            self._blocked = False
        # UNKNOWN never clears an existing suspicion.
        return False

    def accept_matrix(
        self,
        matrix: LetterMatrix,
        *,
        puzzle_id: int,
        stable: bool,
        verified_clear_initial: bool = False,
    ) -> ContentVersion | None:
        """Return a new token only when stable committed letters changed.

        Initial content needs a stable, clear bootstrap observation. While a
        previous identity is suspected, only identity confirmation can unblock.
        The puzzle_id is captured before reading to reject stale observations.
        """
        if puzzle_id != self._puzzle_id or not stable:
            return None
        if self._matrix is None:
            if not verified_clear_initial:
                return None
        elif self._blocked:
            return None
        if matrix == self._matrix:
            return None
        self._matrix = matrix
        self._revision += 1
        self._blocked = False
        return self.version

    def can_render(
        self, version: ContentVersion | None, *, pose_valid: bool, mask_valid: bool
    ) -> bool:
        """Never render a missing, outdated, or ambiguous solution token."""
        return (
            pose_valid
            and mask_valid
            and not self._blocked
            and version is not None
            and version == self.version
        )
