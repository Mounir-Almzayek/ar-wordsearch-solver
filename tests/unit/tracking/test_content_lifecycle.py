from ar_wordsearch.pipeline.content_lifecycle import ContentLifecycle
from ar_wordsearch.tracking.identity import IdentityStatus


def _matrix(letter):
    return tuple(tuple(letter for _ in range(8)) for _ in range(8))


def test_new_content_requires_clear_stable_bootstrap():
    lifecycle = ContentLifecycle()
    puzzle_id = lifecycle.puzzle_id
    matrix = _matrix("A")
    assert lifecycle.accept_matrix(matrix, puzzle_id=puzzle_id, stable=True) is None
    token = lifecycle.accept_matrix(
        matrix, puzzle_id=puzzle_id, stable=True, verified_clear_initial=True
    )
    assert token is not None
    assert lifecycle.can_render(token, pose_valid=True, mask_valid=True)
    assert lifecycle.accept_matrix(matrix, puzzle_id=puzzle_id, stable=True) is None
    assert not lifecycle.can_render(token, pose_valid=False, mask_valid=True)
    assert not lifecycle.can_render(token, pose_valid=True, mask_valid=False)


def test_lost_or_suspected_identity_blocks_stale_solution():
    lifecycle = ContentLifecycle()
    token = lifecycle.accept_matrix(
        _matrix("A"), puzzle_id=lifecycle.puzzle_id, stable=True, verified_clear_initial=True
    )
    lifecycle.mark_lost()
    lifecycle.observe_identity(IdentityStatus.UNKNOWN)
    assert not lifecycle.can_render(token, pose_valid=True, mask_valid=True)
    lifecycle.observe_identity(IdentityStatus.SAME)
    assert lifecycle.can_render(token, pose_valid=True, mask_valid=True)
    lifecycle.observe_identity(IdentityStatus.SUSPECT)
    assert not lifecycle.can_render(token, pose_valid=True, mask_valid=True)
    rejected = lifecycle.accept_matrix(_matrix("B"), puzzle_id=lifecycle.puzzle_id, stable=True)
    assert rejected is None


def test_confirmed_swap_rejects_old_readings_and_old_solution():
    lifecycle = ContentLifecycle()
    old_id = lifecycle.puzzle_id
    old_token = lifecycle.accept_matrix(
        _matrix("A"), puzzle_id=old_id, stable=True, verified_clear_initial=True
    )
    assert lifecycle.observe_identity(IdentityStatus.CHANGED)
    assert lifecycle.puzzle_id != old_id
    stale = lifecycle.accept_matrix(
        _matrix("A"), puzzle_id=old_id, stable=True, verified_clear_initial=True
    )
    assert stale is None
    new_token = lifecycle.accept_matrix(
        _matrix("B"), puzzle_id=lifecycle.puzzle_id, stable=True, verified_clear_initial=True
    )
    assert new_token is not None
    assert not lifecycle.can_render(old_token, pose_valid=True, mask_valid=True)
    assert lifecycle.can_render(new_token, pose_valid=True, mask_valid=True)


def test_content_revision_invalidates_previous_solution():
    lifecycle = ContentLifecycle()
    puzzle_id = lifecycle.puzzle_id
    first = lifecycle.accept_matrix(
        _matrix("A"), puzzle_id=puzzle_id, stable=True, verified_clear_initial=True
    )
    second = lifecycle.accept_matrix(_matrix("B"), puzzle_id=puzzle_id, stable=True)
    assert first is not None and second is not None
    assert first.puzzle_id == second.puzzle_id and second.revision == first.revision + 1
    assert not lifecycle.can_render(first, pose_valid=True, mask_valid=True)
    assert lifecycle.can_render(second, pose_valid=True, mask_valid=True)
