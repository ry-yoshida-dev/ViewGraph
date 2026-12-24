from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, FloatArray, IntegerArray

from .inconsistent_track_policy import InconsistentTrackPolicy
from .keypoint_space import KeypointSpace
from .match_order import MatchOrder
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
    match_order : MatchOrder, default TRIANGLE_SUPPORT
        Order in which ``SPLIT_TRACK`` merges the matches of an inconsistent
        track. Other policies ignore it.

    Raises
    ------
    ValueError
        If the minimum length is less than 1.
    """

    minimum_length: int = 2
    inconsistency_policy: InconsistentTrackPolicy = (
        InconsistentTrackPolicy.DISCARD_TRACK
    )
    match_order: MatchOrder = MatchOrder.TRIANGLE_SUPPORT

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

        Raises
        ------
        ValueError
            If tracks are split by match score and a pair with matches has no
            scores.
        """
        is_splitting = self.inconsistency_policy is InconsistentTrackPolicy.SPLIT_TRACK
        is_scored = is_splitting and self.match_order is MatchOrder.MATCH_SCORE
        scores = self._match_scores(graph) if is_scored else np.empty(0)
        counts = graph.match_counts
        if int(np.sum(counts)) == 0:
            return Tracks(_empty(), _empty(), _empty())
        space, node_flat, node_graph = self._keypoint_graph(graph, counts)
        node_images = space.images_of(node_flat)
        layout = TrackLayout.grouping(node_graph.component_labels())
        if is_splitting:
            layout = self._split(layout, node_graph, node_images, counts, scores)
        layout = layout.selected(self._kept_positions(layout, node_images))
        return Tracks.from_layout(layout, space, node_flat, node_images)

    @staticmethod
    def _keypoint_graph[G](
        graph: ViewGraph[G], match_counts: IntegerArray
    ) -> tuple[KeypointSpace, IntegerArray, UndirectedGraph]:
        # Graph of matched keypoints, numbered in flat order, with one edge per
        # match in concatenated order. The endpoint arrays are freed on return.
        image_dtype = UndirectedGraph.index_dtype(graph.image_count)
        images = np.repeat(graph.image_pairs.astype(image_dtype), match_counts, axis=0)
        matches = np.concatenate([pair.matches for pair in graph.pairs])
        space = KeypointSpace.spanning(images.ravel(), matches.ravel())
        flat = space.flat_indices(images, matches)
        nodes, node_flat = space.distinct(flat, UndirectedGraph.index_dtype(flat.size))
        return space, node_flat, UndirectedGraph(len(node_flat), nodes)

    @staticmethod
    def _match_scores[G](graph: ViewGraph[G]) -> FloatArray:
        # Scores of every match, in the order the matches are concatenated.
        scores: list[FloatArray] = [np.empty(0)]
        for index, pair in enumerate(graph.pairs):
            if pair.match_scores is None and pair.match_count > 0:
                raise ValueError(
                    f"Invalid pair {index}: splitting by match score needs match scores."
                )
            if pair.match_scores is not None:
                scores.append(pair.match_scores)
        return np.concatenate(scores)

    def _split(
        self,
        layout: TrackLayout,
        node_graph: UndirectedGraph,
        node_images: IntegerArray,
        match_counts: IntegerArray,
        scores: FloatArray,
    ) -> TrackLayout:
        # Only inconsistent tracks are rebuilt; the others keep their positions.
        is_bad_track: BoolArray = np.logical_or.reduceat(
            np.logical_not(self._image_starts(layout, node_images)),
            layout.offsets[:-1],
        )
        if not np.any(is_bad_track):
            return layout
        is_bad_node: BoolArray = np.zeros(len(node_images), dtype=np.bool_)
        is_bad_node[layout.nodes[np.repeat(is_bad_track, layout.lengths)]] = True
        bad_nodes = np.flatnonzero(is_bad_node)
        local_nodes = np.cumsum(is_bad_node, dtype=node_graph.edges.dtype) - 1
        # Edges are the matches in concatenated order.
        bad_edges = np.flatnonzero(is_bad_node[node_graph.edges[:, 0]])
        bad_graph = UndirectedGraph(
            len(bad_nodes), local_nodes[node_graph.edges[bad_edges]]
        )
        labels = bad_graph.colorful_component_labels(
            node_images[bad_nodes],
            self._merge_weights(bad_graph, bad_edges, match_counts, scores),
        )
        replacement = TrackLayout.grouping(labels).renamed(bad_nodes)
        return layout.spliced(is_bad_track, replacement)

    def _merge_weights(
        self,
        bad_graph: UndirectedGraph,
        bad_edges: IntegerArray,
        match_counts: IntegerArray,
        scores: FloatArray,
    ) -> FloatArray:
        pairs = np.searchsorted(np.cumsum(match_counts), bad_edges, side="right")
        pair_counts = match_counts[pairs]
        match self.match_order:
            case MatchOrder.MATCH_SCORE:
                return scores[bad_edges]
            case MatchOrder.PAIR_MATCH_COUNT:
                return pair_counts.astype(np.float64)
            case MatchOrder.TRIANGLE_SUPPORT:
                # Triangles first, then the pair's match count; both are small
                # integers, so the float key is exact.
                supports = bad_graph.edge_triangle_counts()
                largest = int(np.max(pair_counts)) + 1
                return (supports * largest + pair_counts).astype(np.float64)

    @staticmethod
    def _image_starts(layout: TrackLayout, node_images: IntegerArray) -> BoolArray:
        # Positions run by track, then node, which orders them by image: a track
        # sees an image twice exactly where two neighbors share track and image.
        images = node_images[layout.nodes]
        is_new_image = layout.is_track_start
        is_new_image[1:] |= np.not_equal(images[1:], images[:-1])
        return is_new_image

    def _kept_positions(
        self, layout: TrackLayout, node_images: IntegerArray
    ) -> BoolArray:
        is_new_image = self._image_starts(layout, node_images)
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
            case InconsistentTrackPolicy.KEEP | InconsistentTrackPolicy.SPLIT_TRACK:
                # Split tracks see no image twice.
                is_kept = np.ones(len(is_new_image), dtype=np.bool_)
        image_counts: IntegerArray = np.add.reduceat(
            np.logical_and(is_kept, is_new_image), starts
        )
        is_long: BoolArray = np.greater_equal(image_counts, self.minimum_length)
        is_position_long: BoolArray = np.repeat(is_long, layout.lengths)
        return np.logical_and(is_kept, is_position_long)
