import numpy as np
import pytest

from view_graph import Tracks


@pytest.fixture
def tracks() -> Tracks:
    return Tracks(
        image_indices=np.array([3, 0, 1, 0, 2, 1]),
        keypoint_indices=np.array([7, 4, 2, 9, 0, 5]),
        track_indices=np.array([1, 0, 1, 1, 0, 2]),
    )


def test_observations_are_sorted_by_track_and_image(tracks: Tracks) -> None:
    np.testing.assert_array_equal(tracks.track_indices, [0, 0, 1, 1, 1, 2])
    np.testing.assert_array_equal(tracks.image_indices, [0, 2, 0, 1, 3, 1])
    np.testing.assert_array_equal(tracks.keypoint_indices, [4, 0, 9, 2, 7, 5])
    assert not tracks.image_indices.flags.writeable
    assert tracks.observation_count == 6
    assert tracks.track_count == 3
    np.testing.assert_array_equal(tracks.lengths, [2, 3, 1])


def test_observations_of_a_track(tracks: Tracks) -> None:
    images, keypoints = tracks.observations(1)
    np.testing.assert_array_equal(images, [0, 1, 3])
    np.testing.assert_array_equal(keypoints, [9, 2, 7])
    with pytest.raises(IndexError):
        _ = tracks.observations(3)


def test_keypoints_in_an_image(tracks: Tracks) -> None:
    keypoints, track_indices = tracks.in_image(1)
    np.testing.assert_array_equal(keypoints, [2, 5])
    np.testing.assert_array_equal(track_indices, [1, 2])
    keypoints, track_indices = tracks.in_image(4)
    assert keypoints.shape == (0,)
    assert track_indices.shape == (0,)


def test_track_lookup(tracks: Tracks) -> None:
    np.testing.assert_array_equal(
        tracks.track_indices_of([0, 0, 0, 3, 5], [4, 9, 5, 7, 0]), [0, 1, -1, 1, -1]
    )
    np.testing.assert_array_equal(
        tracks.track_indices_of(1, [[2, 5], [100, 3]]), [[1, 2], [-1, -1]]
    )
    with pytest.raises(ValueError, match="negative"):
        _ = tracks.track_indices_of(-1, 0)


def test_filtered_renumbers_tracks(tracks: Tracks) -> None:
    long_tracks = tracks.filtered(tracks.lengths >= 2)
    assert long_tracks.track_count == 2
    np.testing.assert_array_equal(long_tracks.track_indices, [0, 0, 1, 1, 1])
    dropped = tracks.filtered([False, True, True])
    np.testing.assert_array_equal(dropped.track_indices, [0, 0, 0, 1])
    with pytest.raises(ValueError, match="boolean"):
        _ = tracks.filtered([1, 0, 1])


def test_filtered_tracks_look_up_like_constructed_tracks(tracks: Tracks) -> None:
    mask = np.array([True, False, True])
    filtered = tracks.filtered(mask)
    observed = mask[tracks.track_indices]
    constructed = Tracks(
        tracks.image_indices[observed],
        tracks.keypoint_indices[observed],
        np.array([0, 0, 1]),
    )
    images = np.repeat(np.arange(5), 11)
    keypoints = np.tile(np.arange(11), 5)
    np.testing.assert_array_equal(
        filtered.track_indices_of(images, keypoints),
        constructed.track_indices_of(images, keypoints),
    )
    np.testing.assert_array_equal(filtered.in_image(0)[0], [4])
    np.testing.assert_array_equal(filtered.lengths, [2, 1])


def test_empty_tracks() -> None:
    tracks = Tracks(*(np.empty(0, dtype=np.int64) for _ in range(3)))
    assert tracks.track_count == 0
    assert tracks.lengths.shape == (0,)
    np.testing.assert_array_equal(tracks.track_indices_of([0], [0]), [-1])
    assert tracks.in_image(0)[0].shape == (0,)


@pytest.mark.parametrize(
    ("images", "keypoints", "track_indices", "message"),
    [
        ([0, 1], [0], [0, 0], "keypoint indices"),
        ([0, 1], [0, 1], [0, 2], "every track"),
        ([0, 0], [3, 3], [0, 1], "observed twice"),
        ([0, -1], [0, 1], [0, 0], "negative"),
        ([[0, 1]], [0, 1], [0, 0], "image indices"),
    ],
)
def test_tracks_reject_invalid_input(
    images: list[int] | list[list[int]],
    keypoints: list[int],
    track_indices: list[int],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        _ = Tracks(np.asarray(images), np.asarray(keypoints), np.asarray(track_indices))


def test_tracks_reject_indices_that_are_not_integers() -> None:
    zero = np.array([0])
    for position, name in enumerate(("image", "keypoint", "track")):
        arrays = [zero, zero, zero]
        arrays[position] = np.array([0.5])
        with pytest.raises(ValueError, match=f"{name} indices: must be integers"):
            _ = Tracks(*arrays)
