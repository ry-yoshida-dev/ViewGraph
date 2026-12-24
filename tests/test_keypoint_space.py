import numpy as np
import pytest

from view_graph.keypoint_space import KeypointSpace


@pytest.fixture
def space() -> KeypointSpace:
    # Image 0 spans 3 keypoints, image 1 none, image 2 spans 5.
    return KeypointSpace.spanning(np.array([0, 2, 0, 2]), np.array([2, 4, 0, 1]))


def test_space_numbers_keypoints_by_image(space: KeypointSpace) -> None:
    np.testing.assert_array_equal(space.offsets, [0, 3, 3, 8])
    assert space.image_count == 3
    assert space.size == 8
    flat = space.flat_indices(np.array([0, 2, 2]), np.array([1, 0, 4]))
    np.testing.assert_array_equal(flat, [1, 3, 7])
    np.testing.assert_array_equal(space.images_of(flat), [0, 2, 2])


def test_space_contains(space: KeypointSpace) -> None:
    np.testing.assert_array_equal(
        space.contains(np.array([0, 0, 1, 2, 3]), np.array([2, 3, 0, 4, 0])),
        [True, False, False, True, False],
    )


@pytest.mark.parametrize("scale", [1, 10**9])
def test_distinct_ranks_flat_indices(scale: int) -> None:
    flat = np.array([[5, 0], [9, 5], [0, 2]]) * scale
    space = KeypointSpace.spanning(np.zeros(1, np.int64), np.array([9 * scale]))
    numbers, distinct = space.distinct(flat, np.int32)
    np.testing.assert_array_equal(numbers, [[2, 0], [3, 2], [0, 1]])
    np.testing.assert_array_equal(distinct, np.array([0, 2, 5, 9]) * scale)


def test_space_rejects_overflowing_keypoints() -> None:
    with pytest.raises(ValueError, match="too large"):
        _ = KeypointSpace.spanning(np.array([0, 1]), np.array([2**62, 2**62]))


def test_empty_space() -> None:
    space = KeypointSpace.spanning(np.empty(0, np.int64), np.empty(0, np.int64))
    assert space.size == 0
    assert not np.any(space.contains(np.array([0]), np.array([0])))
