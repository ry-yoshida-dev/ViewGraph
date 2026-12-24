from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
import numpy.typing as npt
from array_type import BoolArray, FloatArray, IntegerArray


@dataclass(frozen=True, eq=False)
class UndirectedGraph:
    """
    Undirected graph on nodes ``0, ..., N - 1`` given as an edge array.

    Parameters
    ----------
    node_count : int
        Number of nodes N.
    edges : array_like
        Integer node pairs with shape (E, 2). Self-loops and repeated edges are
        allowed.

    Raises
    ------
    ValueError
        If the node count is negative, or an edge is not a pair of node indices.
    """

    node_count: int
    edges: IntegerArray

    def __post_init__(self) -> None:
        """Validate the graph and store a read-only copy of the edges."""
        if self.node_count < 0:
            raise ValueError(
                f"Invalid node count: must not be negative, got {self.node_count}."
            )
        edges = self.index_array(self.edges, self.node_count, "edges")
        if edges.ndim != 2 or edges.shape[-1] != 2:
            raise ValueError(
                f"Invalid edges: must have shape (E, 2), got shape {edges.shape}."
            )
        edges.setflags(write=False)
        object.__setattr__(self, "edges", edges)

    @staticmethod
    def index_array(values: npt.ArrayLike, count: int, name: str) -> IntegerArray:
        """
        Convert ``values`` to a writable int64 copy of indices below ``count``.

        Raises
        ------
        ValueError
            If the values are not integers or lie outside ``[0, count)``.
        """
        array = np.asarray(values)
        if array.size > 0 and not np.issubdtype(array.dtype, np.integer):
            raise ValueError(f"Invalid {name}: must be integers.")
        indices = np.array(array, dtype=np.int64, copy=True)
        if np.any(np.less(indices, 0)) or np.any(np.greater_equal(indices, count)):
            raise ValueError(f"Invalid {name}: must lie in [0, {count}).")
        return indices

    @property
    def edge_count(self) -> int:
        """Return the number of edges E."""
        return len(self.edges)

    def component_labels(self) -> IntegerArray:
        """
        Label the connected components.

        Returns
        -------
        IntegerArray
            Component of each node with shape (N,). Components are numbered
            ``0, 1, ...`` in the order of their smallest node.
        """
        roots: IntegerArray = np.arange(self.node_count, dtype=np.int64)
        first = self.edges[:, 0]
        second = self.edges[:, 1]
        # Hook each root onto the smallest root it shares an edge with, then point
        # every node at its root. Roots only ever decrease, so no cycle can form.
        while True:
            first_roots = roots[first]
            second_roots = roots[second]
            is_crossing = np.not_equal(first_roots, second_roots)
            if not np.any(is_crossing):
                break
            higher = np.maximum(first_roots[is_crossing], second_roots[is_crossing])
            lower = np.minimum(first_roots[is_crossing], second_roots[is_crossing])
            np.minimum.at(roots, higher, lower)
            roots = self._compressed(roots)
        _, labels = np.unique(roots, return_inverse=True)
        return cast(IntegerArray, labels.astype(np.int64))

    def maximum_spanning_forest(self, weights: npt.ArrayLike) -> IntegerArray:
        """
        Select the edges of a maximum-weight spanning forest.

        Parameters
        ----------
        weights : array_like
            Weight of each edge with shape (E,). Ties go to the earlier edge.

        Returns
        -------
        IntegerArray
            Ascending indices of the selected edges. The forest spans every
            connected component, so it has N minus the component count edges.

        Raises
        ------
        ValueError
            If the weights do not have shape (E,) or are not finite.
        """
        values: FloatArray = np.asarray(weights, dtype=np.float64)
        if values.shape != (self.edge_count,):
            raise ValueError(
                f"Invalid weights: must have shape ({self.edge_count},), got shape {values.shape}."
            )
        if not np.all(np.isfinite(values)):
            raise ValueError("Invalid weights: must be finite.")
        # Borůvka's method: every component takes its best outgoing edge each round.
        # A strict order of the edges guarantees that the chosen edges form no cycle.
        edge_by_rank = np.lexsort((np.arange(self.edge_count), -values))
        ranks = np.empty(self.edge_count, dtype=np.int64)
        ranks[edge_by_rank] = np.arange(self.edge_count)
        is_selected: BoolArray = np.zeros(self.edge_count, dtype=np.bool_)
        labels: IntegerArray = np.arange(self.node_count, dtype=np.int64)
        while True:
            first_labels = labels[self.edges[:, 0]]
            second_labels = labels[self.edges[:, 1]]
            crossing = np.flatnonzero(np.not_equal(first_labels, second_labels))
            if len(crossing) == 0:
                break
            components = np.concatenate(
                [first_labels[crossing], second_labels[crossing]]
            )
            candidates = np.concatenate([ranks[crossing], ranks[crossing]])
            order = np.lexsort((candidates, components))
            sorted_components = components[order]
            is_best = np.concatenate(
                [[True], np.not_equal(sorted_components[1:], sorted_components[:-1])]
            )
            is_selected[edge_by_rank[candidates[order][is_best]]] = True
            labels = UndirectedGraph(
                self.node_count, self.edges[is_selected]
            ).component_labels()
        return cast(IntegerArray, np.flatnonzero(is_selected).astype(np.int64))

    @staticmethod
    def _compressed(roots: IntegerArray) -> IntegerArray:
        while True:
            parents = roots[roots]
            if np.array_equal(parents, roots):
                return parents
            roots = parents
