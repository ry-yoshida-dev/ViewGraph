from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, IntegerArray

from .inconsistent_track_policy import InconsistentTrackPolicy
from .keypoint_space import KeypointSpace
from .track_layout import TrackLayout
from .tracks import Tracks
from .undirected_graph import UndirectedGraph
from .view_graph import ViewGraph


def _empty() -> IntegerArray:
    return np.empty(0, dtype=np.int64)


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

        Keypoints are numbered densely per image, the components are found by
        hooking and pointer jumping, and one radix sort groups them into tracks:
        linear time in the number of matches when keypoint indices are dense.

        Returns
        -------
        Tracks
            Tracks numbered in the order of the smallest (image, keypoint) among
            the keypoints joined into them.
        """
        counts = graph.match_counts
        if int(np.sum(counts)) == 0:
            return Tracks(_empty(), _empty(), _empty())
        image_dtype = UndirectedGraph.index_dtype(graph.image_count)
        images = np.repeat(graph.image_pairs.astype(image_dtype), counts, axis=0)
        matches = np.concatenate([pair.matches for pair in graph.pairs])
        space = KeypointSpace.spanning(images.ravel(), matches.ravel())
        flat = space.flat_indices(images, matches)
        nodes, node_flat = space.distinct(flat, UndirectedGraph.index_dtype(flat.size))
        node_graph = UndirectedGraph(len(node_flat), nodes)
        node_images = space.images_of(node_flat)
        layout = TrackLayout.grouping(node_graph.component_labels())
        layout = layout.selected(self._kept_positions(layout, node_images))
        return Tracks.from_layout(layout, space, node_flat, node_images)

    def _kept_positions(
        self, layout: TrackLayout, node_images: IntegerArray
    ) -> BoolArray:
        # Positions run by track, then node, which orders them by image: a track
        # sees an image twice exactly where two neighbors share track and image.
        images = node_images[layout.nodes]
        is_new_image = layout.is_track_start
        is_new_image[1:] |= np.not_equal(images[1:], images[:-1])
        is_repeat = np.logical_not(is_new_image)
        starts = layout.offsets[:-1]
        is_kept: BoolArray
        match self.inconsistency_policy:
            case InconsistentTrackPolicy.DISCARD_TRACK:
                is_bad_track: BoolArray = np.logical_or.reduceat(is_repeat, starts)
                is_kept = np.logical_not(np.repeat(is_bad_track, layout.lengths))
            case InconsistentTrackPolicy.DISCARD_CONFLICTING_OBSERVATIONS:
                is_conflicting = is_repeat.copy()
                is_conflicting[:-1] |= is_repeat[1:]
                is_kept = np.logical_not(is_conflicting)
            case InconsistentTrackPolicy.KEEP:
                is_kept = np.ones(len(images), dtype=np.bool_)
        image_counts: IntegerArray = np.add.reduceat(
            np.logical_and(is_kept, is_new_image), starts
        )
        is_long: BoolArray = np.greater_equal(image_counts, self.minimum_length)
        is_position_long: BoolArray = np.repeat(is_long, layout.lengths)
        return np.logical_and(is_kept, is_position_long)
