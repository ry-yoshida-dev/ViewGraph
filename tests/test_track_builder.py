from typing import cast

import numpy as np
import pytest
from array_type import BoolArray, IntegerArray

from view_graph import ImagePair, InconsistentTrackPolicy, TrackBuilder, ViewGraph
from view_graph.undirected_graph import UndirectedGraph

from .conftest import Scene, random_graph


def reference_tracks(
    graph: ViewGraph[None], minimum_length: int, policy: InconsistentTrackPolicy
) -> tuple[IntegerArray, IntegerArray, IntegerArray]:
    """Build tracks as the first implementation did, with np.unique throughout."""
    counts = graph.match_counts
    images = np.concatenate(
        [
            np.repeat(graph.image_pairs[:, 0], counts),
            np.repeat(graph.image_pairs[:, 1], counts),
        ]
    )
    stacked = np.concatenate([pair.matches for pair in graph.pairs])
    keypoints = np.concatenate([stacked[:, 0], stacked[:, 1]])
    stride = int(np.max(keypoints)) + 1
    keys, nodes = np.unique(images * stride + keypoints, return_inverse=True)
    tracks = UndirectedGraph(len(keys), nodes.reshape(2, -1).T).component_labels()
    node_images = keys // stride
    _, slots, multiplicities = np.unique(
        tracks * graph.image_count + node_images,
        return_inverse=True,
        return_counts=True,
    )
    is_conflicting = np.greater(multiplicities[slots], 1)
    is_kept: BoolArray
    match policy:
        case InconsistentTrackPolicy.DISCARD_TRACK:
            is_bad = np.zeros(int(np.max(tracks)) + 1, dtype=np.bool_)
            is_bad[tracks[is_conflicting]] = True
            is_kept = np.logical_not(is_bad[tracks])
        case InconsistentTrackPolicy.DISCARD_CONFLICTING_OBSERVATIONS:
            is_kept = np.logical_not(is_conflicting)
        case _:
            is_kept = np.ones(len(tracks), dtype=np.bool_)
    slots = np.unique(tracks[is_kept] * graph.image_count + node_images[is_kept])
    image_counts = np.bincount(slots // graph.image_count, minlength=len(tracks))
    is_kept &= np.greater_equal(image_counts[tracks], minimum_length)
    _, numbers = np.unique(tracks[is_kept], return_inverse=True)
    order = np.lexsort((keys[is_kept] % stride, node_images[is_kept], numbers))
    return (
        node_images[is_kept][order],
        keys[is_kept][order] % stride,
        cast(IntegerArray, numbers[order]),
    )


@pytest.mark.parametrize(
    "policy",
    [
        InconsistentTrackPolicy.DISCARD_TRACK,
        InconsistentTrackPolicy.DISCARD_CONFLICTING_OBSERVATIONS,
        InconsistentTrackPolicy.KEEP,
    ],
)
@pytest.mark.parametrize(("seed", "minimum_length"), [(0, 2), (1, 3), (2, 2), (3, 4)])
def test_tracks_match_the_first_implementation(
    policy: InconsistentTrackPolicy, seed: int, minimum_length: int
) -> None:
    graph = random_graph(12, 40, 60, keypoint_count=150, seed=seed)
    tracks = TrackBuilder(minimum_length, policy).build(graph)
    images, keypoints, track_indices = reference_tracks(graph, minimum_length, policy)
    np.testing.assert_array_equal(tracks.image_indices, images)
    np.testing.assert_array_equal(tracks.keypoint_indices, keypoints)
    np.testing.assert_array_equal(tracks.track_indices, track_indices)
    assert tracks.track_indices.dtype == np.int64
    assert tracks.image_indices.dtype == np.int64
    assert tracks.keypoint_indices.dtype == np.int64


def test_tracks_with_sparse_keypoint_indices() -> None:
    graph = random_graph(6, 10, 30, keypoint_count=50, seed=4)
    scale = 10**9
    sparse = ViewGraph(
        graph.image_count,
        [
            ImagePair(pair.first_image, pair.second_image, pair.matches * scale, None)
            for pair in graph.pairs
        ],
    )
    dense_tracks = TrackBuilder().build(graph)
    sparse_tracks = TrackBuilder().build(sparse)
    np.testing.assert_array_equal(
        sparse_tracks.keypoint_indices, dense_tracks.keypoint_indices * scale
    )
    np.testing.assert_array_equal(
        sparse_tracks.track_indices, dense_tracks.track_indices
    )
    np.testing.assert_array_equal(
        sparse_tracks.track_indices_of(
            sparse_tracks.image_indices, sparse_tracks.keypoint_indices
        ),
        sparse_tracks.track_indices,
    )


@pytest.mark.parametrize("policy", list(InconsistentTrackPolicy))
def test_built_tracks_index_like_constructed_tracks(
    policy: InconsistentTrackPolicy,
) -> None:
    graph = random_graph(10, 30, 50, keypoint_count=120, seed=5)
    built = TrackBuilder(inconsistency_policy=policy).build(graph)
    constructed = type(built)(
        built.image_indices[::-1],
        built.keypoint_indices[::-1],
        built.track_indices[::-1],
    )
    np.testing.assert_array_equal(built.track_indices, constructed.track_indices)
    images = np.repeat(np.arange(11), 130)
    keypoints = np.tile(np.arange(130), 11)
    np.testing.assert_array_equal(
        built.track_indices_of(images, keypoints),
        constructed.track_indices_of(images, keypoints),
    )
    for image in range(11):
        for found, expected in zip(
            built.in_image(image), constructed.in_image(image), strict=True
        ):
            np.testing.assert_array_equal(found, expected)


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
