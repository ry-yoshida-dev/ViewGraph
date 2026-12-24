from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
from array_type import BoolArray, IntegerArray

from .inconsistent_track_policy import InconsistentTrackPolicy
from .tracks import Tracks
from .undirected_graph import UndirectedGraph
from .view_graph import ViewGraph


@dataclass(frozen=True)
class TrackBuilder:
    """
    Join the matches of a view graph into tracks.

    Keypoints linked by a chain of matches, across any number of pairs, form one
    track: the connected components of the graph of matched keypoints.

    Parameters
    ----------
    minimum_length : int, default 2
        Fewest distinct images a kept track must be seen in.
    inconsistency_policy : InconsistentTrackPolicy, default DISCARD_TRACK
        What to do with a track that has two keypoints in the same image. It is
        applied before the minimum length.

    Raises
    ------
    ValueError
        If the minimum length is less than 1.
    """

    minimum_length: int = 2
    inconsistency_policy: InconsistentTrackPolicy = (
        InconsistentTrackPolicy.DISCARD_TRACK
    )

    def __post_init__(self) -> None:
        """Validate the settings."""
        if self.minimum_length < 1:
            raise ValueError(
                f"Invalid minimum length: must be at least 1, got {self.minimum_length}."
            )

    def build[G](self, graph: ViewGraph[G]) -> Tracks:
        """
        Build the tracks of ``graph``.

        Returns
        -------
        Tracks
            Tracks numbered in the order of their smallest (image, keypoint).
        """
        matches = [pair.matches for pair in graph.pairs]
        if sum(len(pair_matches) for pair_matches in matches) == 0:
            return Tracks(*(np.empty(0, dtype=np.int64) for _ in range(3)))
        counts = graph.match_counts
        images = np.concatenate(
            [
                np.repeat(graph.image_pairs[:, 0], counts),
                np.repeat(graph.image_pairs[:, 1], counts),
            ]
        )
        stacked = np.concatenate(matches)
        keypoints = np.concatenate([stacked[:, 0], stacked[:, 1]])
        stride = int(np.max(keypoints)) + 1
        keys, nodes = np.unique(images * stride + keypoints, return_inverse=True)
        edges = nodes.reshape(2, -1).T
        tracks = UndirectedGraph(len(keys), edges).component_labels()
        node_images = keys // stride
        node_keypoints = keys % stride
        is_kept = self._consistent(tracks, node_images, graph.image_count)
        is_kept &= self._long_enough(tracks, node_images, is_kept, graph.image_count)
        _, numbers = np.unique(tracks[is_kept], return_inverse=True)
        return Tracks(
            node_images[is_kept],
            node_keypoints[is_kept],
            cast(IntegerArray, numbers.astype(np.int64)),
        )

    def _consistent(
        self, tracks: IntegerArray, images: IntegerArray, image_count: int
    ) -> BoolArray:
        _, slots, multiplicities = np.unique(
            tracks * image_count + images, return_inverse=True, return_counts=True
        )
        is_conflicting: BoolArray = np.greater(multiplicities[slots], 1)
        match self.inconsistency_policy:
            case InconsistentTrackPolicy.DISCARD_TRACK:
                is_bad_track = np.zeros(int(np.max(tracks)) + 1, dtype=np.bool_)
                is_bad_track[tracks[is_conflicting]] = True
                return np.logical_not(is_bad_track[tracks])
            case InconsistentTrackPolicy.DISCARD_CONFLICTING_OBSERVATIONS:
                return np.logical_not(is_conflicting)
            case InconsistentTrackPolicy.KEEP:
                return np.ones(len(tracks), dtype=np.bool_)

    def _long_enough(
        self,
        tracks: IntegerArray,
        images: IntegerArray,
        is_kept: BoolArray,
        image_count: int,
    ) -> BoolArray:
        slots = np.unique(tracks[is_kept] * image_count + images[is_kept])
        image_counts = cast(
            IntegerArray, np.bincount(slots // image_count, minlength=len(tracks))
        )
        return np.greater_equal(image_counts[tracks], self.minimum_length)
