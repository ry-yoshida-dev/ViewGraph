import numpy as np
import pytest

from view_graph import ImagePair, InconsistentTrackPolicy, TrackBuilder, ViewGraph

from .conftest import Scene


def test_tracks_recover_the_points(scene: Scene) -> None:
    tracks = TrackBuilder().build(scene.graph())
    seen_twice = np.flatnonzero(np.sum(scene.is_visible, axis=0) >= 2)
    assert tracks.track_count == len(seen_twice)
    for track in range(tracks.track_count):
        images, keypoints = tracks.observations(track)
        point = np.flatnonzero(
            np.equal(scene.keypoints[images[0:1]], keypoints[0:1, np.newaxis]).ravel()
        )
        np.testing.assert_array_equal(
            images, np.flatnonzero(scene.is_visible[:, point[0]])
        )
        np.testing.assert_array_equal(keypoints, scene.keypoints[images, point[0]])


def test_tracks_join_matches_along_chains(scene: Scene) -> None:
    graph = scene.graph()
    chain = graph.maximum_spanning_forest()
    assert chain.pair_count < graph.pair_count
    tracks = TrackBuilder(minimum_length=3).build(chain)
    np.testing.assert_array_less(2, tracks.lengths)


def test_minimum_length_counts_images(scene: Scene) -> None:
    graph = scene.graph()
    counts = np.sum(scene.is_visible, axis=0)
    for minimum_length in (2, 3, 4):
        tracks = TrackBuilder(minimum_length=minimum_length).build(graph)
        assert tracks.track_count == int(np.sum(counts >= minimum_length))


def conflicting_graph() -> ViewGraph[None]:
    # Keypoint 0 of image 0 matches keypoints 0 and 1 of image 1, and image 2
    # sees the same track once.
    return ViewGraph(
        3,
        [
            ImagePair(0, 1, np.array([[0, 0], [0, 1], [5, 5]]), None),
            ImagePair(1, 2, np.array([[1, 3], [5, 6]]), None),
        ],
    )


def test_inconsistent_tracks_are_discarded_by_default() -> None:
    tracks = TrackBuilder().build(conflicting_graph())
    assert tracks.track_count == 1
    np.testing.assert_array_equal(tracks.observations(0)[1], [5, 5, 6])


def test_conflicting_observations_are_discarded() -> None:
    policy = InconsistentTrackPolicy.DISCARD_CONFLICTING_OBSERVATIONS
    tracks = TrackBuilder(inconsistency_policy=policy).build(conflicting_graph())
    np.testing.assert_array_equal(tracks.lengths, [2, 3])
    np.testing.assert_array_equal(tracks.observations(0)[0], [0, 2])
    tracks = TrackBuilder(minimum_length=3, inconsistency_policy=policy).build(
        conflicting_graph()
    )
    assert tracks.track_count == 1


def test_inconsistent_tracks_are_kept() -> None:
    policy = InconsistentTrackPolicy.KEEP
    tracks = TrackBuilder(inconsistency_policy=policy).build(conflicting_graph())
    np.testing.assert_array_equal(tracks.lengths, [4, 3])
    np.testing.assert_array_equal(tracks.observations(0)[0], [0, 1, 1, 2])


def test_graph_without_matches() -> None:
    empty = np.empty((0, 2), dtype=np.int64)
    graph = ViewGraph(2, [ImagePair(0, 1, empty, None)])
    assert TrackBuilder().build(graph).track_count == 0
    no_images: ViewGraph[None] = ViewGraph(0, [])
    assert TrackBuilder().build(no_images).track_count == 0


def test_builder_rejects_invalid_minimum_length() -> None:
    with pytest.raises(ValueError, match="minimum length"):
        _ = TrackBuilder(minimum_length=0)
