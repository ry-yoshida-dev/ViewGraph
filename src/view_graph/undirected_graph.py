from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
import numpy.typing as npt
from array_type import BoolArray, FloatArray, IntegerArray

from .adjacency import Adjacency

_INT32_LIMIT = int(np.iinfo(np.int32).max)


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
        allowed. They are stored read-only as int32 when N fits, else int64, to
        halve the memory traffic of large graphs.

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
        edges = self.index_array(
            self.edges, self.node_count, "edges", self.index_dtype(self.node_count)
        )
        if edges.ndim != 2 or edges.shape[-1] != 2:
            raise ValueError(
                f"Invalid edges: must have shape (E, 2), got shape {edges.shape}."
            )
        edges.setflags(write=False)
        object.__setattr__(self, "edges", edges)

    @staticmethod
    def index_array(
        values: npt.ArrayLike,
        count: int,
        name: str,
        dtype: type[np.signedinteger] = np.int64,
    ) -> IntegerArray:
        """
        Convert ``values`` to a writable copy of indices below ``count``.

        Parameters
        ----------
        values : array_like
            Integer indices.
        count : int
            Exclusive upper bound of the indices.
        name : str
            Name of the values in error messages.
        dtype : type[np.signedinteger], default np.int64
            Integer type of the copy. It must hold ``count - 1``.

        Raises
        ------
        ValueError
            If the values are not integers or lie outside ``[0, count)``.
        """
        array: npt.NDArray[np.generic] = np.asarray(values)
        if array.size > 0 and not np.issubdtype(array.dtype, np.integer):
            raise ValueError(f"Invalid {name}: must be integers.")
        # The dtype check above narrows the array, which no annotation can express.
        indices = cast(IntegerArray, array)
        if indices.size > 0 and (
            int(np.min(indices)) < 0 or int(np.max(indices)) >= count
        ):
            raise ValueError(f"Invalid {name}: must lie in [0, {count}).")
        return np.array(indices, dtype=dtype, copy=True)

    @staticmethod
    def index_dtype(count: int) -> type[np.signedinteger]:
        """Return int32 when it holds the indices ``[0, count)``, else int64."""
        return np.int32 if count <= _INT32_LIMIT else np.int64

    @property
    def edge_count(self) -> int:
        """Return the number of edges E."""
        return len(self.edges)

    def adjacency(self) -> Adjacency:
        """Return the neighbors of every node in compressed sparse row form."""
        return Adjacency.from_edges(self.node_count, self.edges)

    def component_labels(self) -> IntegerArray:
        """
        Label the connected components.

        Each round hooks every root onto the smallest root it shares an edge with,
        then points every node straight at its root. Every root with an edge to
        another tree takes part in a merge, so the trees of a component at least
        halve per round: ``O(log N)`` rounds. Edges are contracted to their roots
        and dropped once both ends share one, so later rounds touch only the
        edges still between trees.

        Returns
        -------
        IntegerArray
            Component of each node with shape (N,), in the dtype of the edges.
            Components are numbered ``0, 1, ...`` in the order of their smallest
            node.
        """
        dtype = self.index_dtype(self.node_count)
        roots: IntegerArray = np.arange(self.node_count, dtype=dtype)
        lower: IntegerArray = self.edges[:, 0]
        higher: IntegerArray = self.edges[:, 1]
        while len(lower) > 0:
            first_roots = roots[lower]
            second_roots = roots[higher]
            is_crossing = np.not_equal(first_roots, second_roots)
            first_roots = first_roots[is_crossing]
            second_roots = second_roots[is_crossing]
            lower = np.minimum(first_roots, second_roots)
            higher = np.maximum(first_roots, second_roots)
            # Roots only ever decrease, so no cycle can form.
            np.minimum.at(roots, higher, lower)
            roots = self._compressed(roots)
        return self._dense_labels(roots)

    def maximum_spanning_forest(self, weights: npt.ArrayLike) -> IntegerArray:
        """
        Select the edges of a maximum-weight spanning forest.

        Borůvka's method: every component takes its best outgoing edge, the
        chosen edges contract the components, and edges inside one component are
        dropped, in ``O(log N)`` rounds of linear work. Ties go to the earlier
        edge, which makes the order strict, so the forest is the one Kruskal's
        method selects.

        Parameters
        ----------
        weights : array_like
            Weight of each edge with shape (E,).

        Returns
        -------
        IntegerArray
            Ascending int64 indices of the selected edges. The forest spans every
            connected component, so it has N minus the component count edges.

        Raises
        ------
        ValueError
            If the weights do not have shape (E,) or are not finite.
        """
        values = self._edge_weights(weights)
        edge_by_rank = np.argsort(-values, kind="stable")
        # Edges are kept in rank order, so a rank is also a position in edge_by_rank
        # and searchsorted finds the remaining edges by rank.
        ranks: IntegerArray = np.arange(self.edge_count)
        ordered = self.edges[edge_by_rank]
        first: IntegerArray = ordered[:, 0]
        second: IntegerArray = ordered[:, 1]
        is_kept = np.not_equal(first, second)
        ranks, first, second = ranks[is_kept], first[is_kept], second[is_kept]
        is_selected: BoolArray = np.zeros(self.edge_count, dtype=np.bool_)
        component_count = self.node_count
        while len(ranks) > 0:
            best = np.full(component_count, self.edge_count, dtype=np.int64)
            np.minimum.at(best, first, ranks)
            np.minimum.at(best, second, ranks)
            has_edge = np.less(best, self.edge_count)
            components = np.flatnonzero(has_edge)
            positions = np.searchsorted(ranks, best[has_edge])
            is_selected[edge_by_rank[ranks[positions]]] = True
            first_ends = first[positions]
            parents = np.arange(component_count)
            parents[components] = np.where(
                np.equal(first_ends, components), second[positions], first_ends
            )
            # The strict order leaves only two-cycles, where two components chose
            # the same edge: the smaller one becomes the root.
            is_root = np.logical_and(
                np.equal(parents[parents], np.arange(component_count)),
                np.less(np.arange(component_count), parents),
            )
            parents[is_root] = np.flatnonzero(is_root)
            labels = self._dense_labels(self._compressed(parents))
            component_count = int(np.max(labels)) + 1
            first, second = labels[first], labels[second]
            is_kept = np.not_equal(first, second)
            ranks, first, second = ranks[is_kept], first[is_kept], second[is_kept]
        return np.flatnonzero(is_selected).astype(np.int64)

    def _edge_weights(self, weights: npt.ArrayLike) -> FloatArray:
        values: FloatArray = np.asarray(weights, dtype=np.float64)
        if values.shape != (self.edge_count,):
            raise ValueError(
                f"Invalid weights: must have shape ({self.edge_count},), got shape {values.shape}."
            )
        if not np.all(np.isfinite(values)):
            raise ValueError("Invalid weights: must be finite.")
        return values

    @staticmethod
    def _compressed(parents: IntegerArray) -> IntegerArray:
        while True:
            grandparents = parents[parents]
            if np.array_equal(grandparents, parents):
                return grandparents
            parents = grandparents

    @staticmethod
    def _dense_labels(roots: IntegerArray) -> IntegerArray:
        # Every node points straight at its root. Numbering the roots in ascending
        # order numbers the trees by their root, which hooking makes the smallest node.
        is_root = np.equal(roots, np.arange(len(roots)))
        numbers = np.cumsum(is_root, dtype=roots.dtype) - 1
        return numbers[roots]
