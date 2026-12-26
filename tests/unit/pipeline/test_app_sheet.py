import cv2
import numpy as np
import pytest

from ar_wordsearch.pipeline.sheet import BentSheet, SheetFollower, find_bent_sheets

CORNERS = np.float32([[180, 90], [520, 110], [500, 420], [150, 400]])
UNIT = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
FLAT = np.zeros(5)


def arc(height):
    """Polynomial of a side that bows by this share of the page."""
    return np.array([0, 0, -4 * height, 4 * height, 0])


def sheet(top=0.08, bottom=0.05, side=0.02):
    matrix = cv2.getPerspectiveTransform(UNIT, CORNERS)
    return BentSheet(matrix, (arc(top), arc(side), arc(bottom), arc(side)))


def frame_mask(bent, moved=(0, 0)):
    """Ink mask with the printed frame of a bent sheet."""
    line = np.linspace(0, 1, 60)
    edge = np.concatenate([a + (b - a) * line[:, None] for a, b in zip(UNIT, np.roll(UNIT, -1, 0))])
    flat = cv2.perspectiveTransform(edge[None].astype(np.float64), bent.unit_to_image)[0]
    mask = np.zeros((480, 640), np.uint8)
    points = np.rint(bent.bend(flat) + moved).astype(np.int32)
    cv2.polylines(mask, [points], True, 255, 3)
    return mask


def random_points(count=200):
    unit = np.random.default_rng(0).uniform(0.02, 0.98, (count, 2))
    return cv2.perspectiveTransform(unit[None], sheet().unit_to_image)[0]


def test_unbend_is_the_inverse_of_bend():
    bent, points = sheet(), random_points()
    assert np.linalg.norm(bent.bend(points) - points, axis=1).max() > 20
    assert np.abs(bent.unbend(bent.bend(points)) - points).max() < 0.05
    assert bent.depth_px == pytest.approx(27, abs=4)
    assert np.allclose(bent.bend(bent.corners), CORNERS, atol=1e-3)


@pytest.mark.parametrize("top, bottom", [(0.08, 0.05), (-0.1, -0.06), (0.0, 0.0), (0.12, -0.04)])
def test_bend_is_measured_from_the_frame(top, bottom):
    true = sheet(top, bottom)
    found = find_bent_sheets(frame_mask(true))
    points = random_points()
    assert found
    for shape in found:  # outer and inner edge of the printed line
        assert np.linalg.norm(shape.bend(points) - true.bend(points), axis=1).max() < 4


def test_flatten_makes_the_frame_straight_and_curve_bends_it_back():
    bent = sheet()
    mask = frame_mask(bent)
    straight = np.zeros_like(mask)
    cv2.polylines(straight, [np.rint(CORNERS).astype(np.int32)], True, 255, 9)
    flat = bent.flatten(mask)
    assert (flat[straight == 0] > 127).mean() < 0.001 < (mask[straight == 0] > 127).mean()
    layer = np.dstack([straight] * 4)
    curved = bent.curve(layer)[..., 0]
    assert (curved[mask > 0] > 127).mean() > 0.98


def test_layer_that_covers_only_a_part_is_bent_in_the_same_way():
    bent = sheet()
    place = np.dstack(np.meshgrid(np.arange(640), np.arange(480))).astype(np.float32)
    exact = bent.unbend(place.reshape(-1, 2)).reshape(480, 640, 2)[90:430, 160:510]
    whole = bent.curve(place)[90:430, 160:510]
    part = bent.curve(place[60:460, 100:600], (100, 60))[30:370, 60:410]
    assert np.abs(whole - exact).max() < 1 and np.abs(part - exact).max() < 1


def test_other_shapes_are_ignored():
    mask = np.zeros((480, 640), np.uint8)
    cv2.circle(mask, (150, 150), 90, 255, 3)
    cv2.fillPoly(
        mask, [np.int32([[300, 60], [420, 300], [560, 80], [430, 160]])], 255
    )  # not convex
    cv2.rectangle(mask, (20, 400), (60, 440), 255, 2)  # too small
    assert find_bent_sheets(mask) == []
    assert find_bent_sheets(np.zeros_like(mask)) == []


def test_follower_keeps_the_bend_when_the_frame_is_hidden():
    bent, follower = sheet(), SheetFollower()
    assert follower.update(frame_mask(bent), 1.0, None) is not None
    pose = np.array([[2.0, 0, 100], [0, 2.0, 50], [0, 0, 1]])
    follower.locate(pose)
    points = random_points()
    for step in range(1, 6):
        move = np.array([[1, 0, 4.0 * step], [0, 1, 3.0 * step], [0, 0, 1]])
        present = follower.update(np.zeros((480, 640), np.uint8), 1.0, move @ pose)
        shift = 4.0 * step, 3.0 * step
        assert np.abs(present.bend(points + shift) - bent.bend(points) - shift).max() < 4
        follower.locate(move @ pose)


def test_follower_does_not_jump_to_another_shape():
    bent, follower = sheet(), SheetFollower()
    follower.update(frame_mask(bent), 1.0, None)
    follower.locate(np.eye(3))
    other = np.zeros((480, 640), np.uint8)
    cv2.rectangle(other, (40, 40), (600, 460), 255, 3)
    before = follower.sheet.corners
    assert np.allclose(follower.update(other, 1.0, np.eye(3)).corners, before, atol=1e-6)


def test_search_can_try_every_shape():
    mask = np.zeros((480, 640), np.uint8)
    cv2.rectangle(mask, (30, 30), (610, 450), 255, 3)
    cv2.rectangle(mask, (200, 150), (400, 330), 255, 3)
    follower, sizes = SheetFollower(), set()
    for _ in range(4):
        corners = follower.update(mask, 0.5, None).corners
        sizes.add(round(float(np.ptp(corners[:, 0])) / 40))
        follower.next_choice()
    assert len(sizes) == 2  # both frames, in pixels of the full image
    assert max(sizes) == 29


def cut(mask, *places):
    """Hide parts of the printed line, as fingers do that are as bright as the paper."""
    mask = mask.copy()
    for x, y in places:
        cv2.circle(mask, (x, y), 28, 0, -1)
    return mask


@pytest.mark.parametrize("places", [[(508, 270)], [(508, 270), (170, 260)]])
def test_frame_under_fingers_is_completed(places):
    true = sheet()
    mask = cut(frame_mask(true), *places)
    assert find_bent_sheets(mask) == []
    found = find_bent_sheets(mask, partly_hidden=True)
    points = random_points()
    assert found
    assert np.linalg.norm(found[0].bend(points) - true.bend(points), axis=1).max() < 5


def test_two_sides_are_not_a_frame():
    mask = np.zeros((480, 640), np.uint8)
    cv2.polylines(mask, [np.int32([[100, 400], [100, 60], [520, 60]])], False, 255, 3)
    assert find_bent_sheets(mask, partly_hidden=True) == []


def test_follower_updates_the_bend_under_fingers():
    follower = SheetFollower()
    places = (508, 270), (170, 260)
    follower.update(cut(frame_mask(sheet(0.02, 0.02)), *places), 1.0, None)
    true, points = sheet(0.06, 0.05), random_points()
    for _ in range(8):
        follower.locate(np.eye(3))
        found = follower.update(cut(frame_mask(true), *places), 1.0, np.eye(3))
    assert np.linalg.norm(found.bend(points) - true.bend(points), axis=1).max() < 5
