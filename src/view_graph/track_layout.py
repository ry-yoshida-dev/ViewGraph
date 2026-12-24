from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, IntegerArray

from .radix_sort import radix_argsort


@dataclass(frozen=True, eq=False)
class TrackLayout:
    """
    Nodes grouped into tracks: positions sorted by track, then node.

    Parameters
    ----------
    nodes : IntegerArray
        Node at each position, with shape (P,).
    offsets : IntegerArray
        First position of each track, then P, with shape (T + 1,). Every track
        has at least one position.
    """

    nodes: IntegerArray
    offsets: IntegerArray

    @classmethod
    def grouping(cls, labels: IntegerArray) -> TrackLayout:
        """
        Group the nodes ``0, ..., N - 1`` by their track label.

        One stable radix sort of the labels, in linear time: nodes enter in
        ascending order, so each track lists them ascending.

        Parameters
        ----------
        labels : IntegerArray
            Track of each node with shape (N,), numbered ``0, ..., T - 1`` with
            every track used. They are trusted, not checked.
        """
        track_count = int(np.max(labels)) + 1 if len(labels) > 0 else 0
        offsets = np.zeros(track_count + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(np.bincount(labels, minlength=track_count))
        nodes = radix_argsort(labels, track_count).astype(labels.dtype)
        return cls(nodes, offsets)

    @property
    def track_count(self) -> int:
        """Return the number of tracks T."""
        return len(self.offsets) - 1

    @property
    def lengths(self) -> IntegerArray:
        """Return the number of positions of each track, with shape (T,)."""
        return np.diff(self.offsets)

    @property
    def is_track_start(self) -> BoolArray:
        """Return whether each position is the first of its track, with shape (P,)."""
        is_start: BoolArray = np.zeros(len(self.nodes), dtype=np.bool_)
        is_start[self.offsets[:-1]] = True
        return is_start

    def track_indices(self) -> IntegerArray:
        """Return the int64 track of each position, with shape (P,)."""
        return np.repeat(np.arange(self.track_count, dtype=np.int64), self.lengths)

    def renamed(self, names: IntegerArray) -> TrackLayout:
        """Return the layout with each node replaced by ``names[node]``."""
        return TrackLayout(names[self.nodes], self.offsets)

    def selected(self, is_kept: BoolArray) -> TrackLayout:
        """
        Keep the positions selected by a mask, in their order.

        Tracks left empty are removed and the rest renumbered in their order.
        """
        lengths = np.bincount(self.track_indices()[is_kept], minlength=self.track_count)
        offsets = np.zeros(int(np.count_nonzero(lengths)) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(lengths[lengths > 0])
        return TrackLayout(self.nodes[is_kept], offsets)

    def spliced(self, is_replaced: BoolArray, replacement: TrackLayout) -> TrackLayout:
        """
        Replace some tracks by others, in linear time.

        Both layouts must order their tracks by first node, as :meth:`grouping`
        does; the result keeps that order by merging them.

        Parameters
        ----------
        is_replaced : BoolArray
            Whether each track is removed, with shape (T,).
        replacement : TrackLayout
            Tracks to insert. Their nodes must not appear in the kept tracks.
        """
        kept_tracks = np.flatnonzero(np.logical_not(is_replaced))
        kept_firsts = self.nodes[self.offsets[kept_tracks]]
        inserted_firsts = replacement.nodes[replacement.offsets[:-1]]
        kept_ranks = np.arange(len(kept_tracks)) + np.searchsorted(
            inserted_firsts, kept_firsts
        )
        inserted_ranks = np.arange(replacement.track_count) + np.searchsorted(
            kept_firsts, inserted_firsts
        )
        lengths = np.empty(len(kept_tracks) + replacement.track_count, dtype=np.int64)
        lengths[kept_ranks] = self.lengths[kept_tracks]
        lengths[inserted_ranks] = replacement.lengths
        offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(lengths)
        rank_of_track = np.full(self.track_count, -1, dtype=np.int64)
        rank_of_track[kept_tracks] = kept_ranks
        nodes = np.empty(int(np.sum(lengths)), dtype=self.nodes.dtype)
        tracks = self.track_indices()
        is_kept = np.logical_not(is_replaced[tracks])
        kept_positions = np.flatnonzero(is_kept)
        kept_tracks_of_positions = tracks[kept_positions]
        nodes[
            offsets[rank_of_track[kept_tracks_of_positions]]
            + kept_positions
            - self.offsets[kept_tracks_of_positions]
        ] = self.nodes[kept_positions]
        inserted_tracks = replacement.track_indices()
        nodes[
            offsets[inserted_ranks[inserted_tracks]]
            + np.arange(len(replacement.nodes))
            - replacement.offsets[inserted_tracks]
        ] = replacement.nodes
        return TrackLayout(nodes, offsets)
