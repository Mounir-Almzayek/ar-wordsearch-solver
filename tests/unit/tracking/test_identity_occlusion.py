import cv2
import numpy as np

from ar_wordsearch.tracking.identity import IdentityGate, IdentityStatus
from ar_wordsearch.tracking.occlusion import (
    OcclusionEstimate,
    estimate_occlusion,
    visible_cells,
)


def _grid():
    grid = np.full((320, 320), 210, np.uint8)
    for row in range(8):
        for col in range(8):
            cv2.putText(
                grid,
                "H",
                (col * 40 + 7, row * 40 + 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                30,
                2,
            )
    return grid


def test_uniform_lighting_change_is_not_occlusion():
    reference = _grid()
    brighter = np.clip(reference.astype(np.int16) + 25, 0, 255).astype(np.uint8)
    mask = estimate_occlusion(reference, brighter, (8, 8))
    assert mask.valid
    assert mask.coverage < 0.01


def test_occlusion_changes_cell_visibility():
    reference = _grid()
    current = reference.copy()
    current[:80, :] = 120
    mask = estimate_occlusion(reference, current, (8, 8))
    assert mask.valid
    assert mask.coverage == 0.25
    assert mask.mask_g[:80, :].all()
    cells = visible_cells(mask, 8, 8, 40)
    assert not cells[0, 0]
    assert cells[-1, -1]


def test_invalid_occlusion_is_not_clear():
    mask = OcclusionEstimate(np.zeros((80, 80), bool), 0.0, False)
    assert not visible_cells(mask, 8, 8, 10).any()


def test_identity_requires_independent_confirmation():
    gate = IdentityGate()
    reference = _grid()
    visible = np.ones((8, 8), bool)
    gate.set_reference(reference, (8, 8))
    assert gate.observe(reference, (8, 8), visible, stable=True) is IdentityStatus.SAME
    other = np.full_like(reference, 120)
    assert gate.observe(other, (8, 8), visible, stable=False) is IdentityStatus.UNKNOWN
    for _ in range(3):
        result = gate.observe(other, (8, 8), visible, stable=True, content_mismatch=False)
    assert result is IdentityStatus.SUSPECT
    for _ in range(3):
        result = gate.observe(other, (8, 8), visible, stable=True, content_mismatch=True)
    assert result is IdentityStatus.CHANGED
    gate.reset()
    assert gate.observe(other, (8, 8), visible, stable=True) is IdentityStatus.UNKNOWN


def test_affine_shadow_preserving_glyphs_is_not_occlusion():
    reference = _grid()
    current = reference.copy()
    current[:, :160] = (reference[:, :160].astype(np.float32) * 0.55 + 12).astype(np.uint8)
    mask = estimate_occlusion(reference, current, (8, 8))
    assert mask.valid
    assert mask.coverage <= 0.125


def test_light_colored_occluder_destroys_structure():
    reference = _grid()
    current = reference.copy()
    current[:80, :] = 205
    mask = estimate_occlusion(reference, current, (8, 8))
    assert mask.valid
    assert mask.mask_g[:80].all()
    assert not mask.mask_g[80:].any()


def test_narrow_dark_pen_masks_intersected_cells():
    reference = _grid()
    current = reference.copy()
    current[52:61, :] = 10
    mask = estimate_occlusion(reference, current, (8, 8))
    assert mask.valid
    assert mask.mask_g[52:61].mean() >= 0.875
    assert not mask.mask_g[160:].any()


def test_identity_preserves_structure_under_affine_shadow():
    gate = IdentityGate()
    reference = _grid()
    gate.set_reference(reference, (8, 8))
    current = (reference.astype(np.float32) * 0.55 + 12).astype(np.uint8)
    visible = np.ones((8, 8), bool)
    assert gate.observe(current, (8, 8), visible, stable=True) is IdentityStatus.SAME


def test_interrupted_mismatch_does_not_accumulate_confirmation():
    gate = IdentityGate()
    reference = _grid()
    visible = np.ones((8, 8), bool)
    gate.set_reference(reference, (8, 8))
    other = np.full_like(reference, 120)
    for _ in range(5):
        assert (
            gate.observe(other, (8, 8), visible, stable=True, content_mismatch=True)
            is IdentityStatus.SUSPECT
        )
        gate.interrupt()
