from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
import numpy.typing as npt
from array_type import BoolArray, FloatArray, IntegerArray

from .adjacency import Adjacency
from .radix_sort import radix_argsort

_INT32_LIMIT = int(np.iinfo(np.int32).max)
_INT64_LIMIT = int(np.iinfo(np.int64).max)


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
        then points every node straight at its root. A root that no merge of a
        round involves is next to a smaller one afterwards and hooks in the next,
        so the trees of a component at least halve every two rounds:
        ``O(log N)`` rounds. Edges are contracted to their roots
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

    def edge_triangle_counts(self) -> IntegerArray:
        """
        Count the triangles through each edge.

        A triangle through edge (u, v) is a node adjacent to both; repeated edges
        count once and self-loops close none. Each edge scans the neighbors of
        its end with fewer of them and looks the closing edges up by binary
        search: ``O(sum of min(deg u, deg v))`` work, at most ``O(E sqrt(E))``.

        Returns
        -------
        IntegerArray
            int64 number of triangles through each edge, with shape (E,).

        Raises
        ------
        ValueError
            If the node count is too large to key node pairs in int64.
        """
        node_count = self.node_count
        if node_count * node_count > _INT64_LIMIT:
            raise ValueError(
                f"Invalid graph: {node_count} nodes are too many to key node pairs."
            )
        first = self.edges[:, 0].astype(np.int64)
        second = self.edges[:, 1].astype(np.int64)
        is_link = np.not_equal(first, second)
        keys = (
            np.minimum(first, second)[is_link] * node_count
            + np.maximum(first, second)[is_link]
        )
        order = radix_argsort(keys, node_count * node_count)
        sorted_keys = keys[order]
        is_distinct: BoolArray = np.ones(len(keys), dtype=np.bool_)
        is_distinct[1:] = np.not_equal(sorted_keys[1:], sorted_keys[:-1])
        distinct_keys = sorted_keys[is_distinct]
        link_numbers = np.empty(len(keys), dtype=np.int64)
        link_numbers[order] = np.cumsum(is_distinct) - 1
        lower = distinct_keys // max(node_count, 1)
        upper = distinct_keys % max(node_count, 1)
        adjacency = Adjacency.from_edges(node_count, np.stack([lower, upper], axis=1))
        degrees = np.diff(adjacency.offsets)
        is_lower_smaller = np.less_equal(degrees[lower], degrees[upper])
        scanned = np.where(is_lower_smaller, lower, upper)
        other = np.where(is_lower_smaller, upper, lower)
        scan_counts = degrees[scanned]
        owners = np.repeat(np.arange(len(distinct_keys)), scan_counts)
        within = np.arange(len(owners)) - np.repeat(
            np.cumsum(scan_counts) - scan_counts, scan_counts
        )
        candidates = adjacency.neighbors[
            np.repeat(adjacency.offsets[scanned], scan_counts) + within
        ]
        ends = other[owners]
        closing = np.minimum(ends, candidates) * node_count + np.maximum(
            ends, candidates
        )
        positions = np.minimum(
            np.searchsorted(distinct_keys, closing), max(len(distinct_keys) - 1, 0)
        )
        is_closed = np.equal(distinct_keys[positions], closing)
        supports = np.bincount(owners[is_closed], minlength=len(distinct_keys))
        counts = np.zeros(self.edge_count, dtype=np.int64)
        counts[is_link] = supports[link_numbers]
        return counts

    def colorful_component_labels(
        self, colors: npt.ArrayLike, weights: npt.ArrayLike
    ) -> IntegerArray:
        """
        Label components that hold at most one node of each color.

        Kruskal's method with a refusal: edges are merged from the heaviest, and
        an edge is skipped when its two components share a color. This is the
        greedy method for the colorful components problem, whose optimum (fewest
        edges cut) is NP-hard. Components without a repeated color come out
        whole.

        The edges are processed in rounds: an edge whose rank is the best of
        both its components is decided in parallel with all other such edges,
        which form a matching, so each decision sees the same two components as
        in the sequential method and the result is identical to it. Refused
        edges are dropped with every edge between the same two components, as
        components only grow. The rounds depend on the weight order, typically
        a few dozen; each costs linear work in the undecided edges and the nodes
        of components that still have some.

        Parameters
        ----------
        colors : array_like
            Non-negative integer color of each node with shape (N,).
        weights : array_like
            Weight of each edge with shape (E,). Ties go to the earlier edge.

        Returns
        -------
        IntegerArray
            Component of each node with shape (N,), in the dtype of the edges.
            Components are numbered ``0, 1, ...`` in the order of their smallest
            node.

        Raises
        ------
        ValueError
            If the colors are not non-negative integers with shape (N,), or the
            weights do not have shape (E,) or are not finite.
        """
        color_array = self.index_array(colors, _INT64_LIMIT, "colors")
        if color_array.shape != (self.node_count,):
            raise ValueError(
                f"Invalid colors: must have shape ({self.node_count},), got shape {color_array.shape}."
            )
        values = self._edge_weights(weights)
        color_bound = int(np.max(color_array)) + 1 if self.node_count > 0 else 1
        if color_bound > self.node_count:
            # Rank sparse colors so that (slot, color) keys cannot overflow.
            _, color_array = np.unique(color_array, return_inverse=True)
            color_bound = self.node_count
        dtype = self.index_dtype(self.node_count)
        components: IntegerArray = np.arange(self.node_count, dtype=dtype)
        edge_by_rank = np.argsort(-values, kind="stable")
        ordered = self.edges[edge_by_rank]
        # Edges between nodes of one color can never be merged.
        is_kept = np.not_equal(color_array[ordered[:, 0]], color_array[ordered[:, 1]])
        ranks: IntegerArray = np.flatnonzero(is_kept)
        kept = ordered[is_kept]
        first: IntegerArray = kept[:, 0]
        second: IntegerArray = kept[:, 1]
        # Scratch arrays indexed by component, reset after each use so that every
        # round costs time in the touched entries only.
        best = np.full(self.node_count, self.edge_count, dtype=np.int64)
        slots = np.full(self.node_count, -1, dtype=np.int64)
        partners = np.full(self.node_count, -1, dtype=dtype)
        names: IntegerArray = np.arange(self.node_count, dtype=dtype)
        has_edge: BoolArray = np.zeros(self.node_count, dtype=np.bool_)
        has_edge[first] = True
        has_edge[second] = True
        active_nodes = np.flatnonzero(has_edge)
        has_edge[active_nodes] = False
        while len(ranks) > 0:
            best[first] = self.edge_count
            best[second] = self.edge_count
            np.minimum.at(best, first, ranks)
            np.minimum.at(best, second, ranks)
            is_decided = np.logical_and(
                np.equal(best[first], ranks), np.equal(best[second], ranks)
            )
            pair_first, pair_second = first[is_decided], second[is_decided]
            pair_count = len(pair_first)
            slots[pair_first] = np.arange(pair_count)
            slots[pair_second] = np.arange(pair_count)
            node_slots = slots[components[active_nodes]]
            is_paired = np.greater_equal(node_slots, 0)
            keys = np.sort(
                node_slots[is_paired] * color_bound
                + color_array[active_nodes[is_paired]]
            )
            is_refused = np.zeros(pair_count, dtype=np.bool_)
            is_refused[keys[1:][np.equal(keys[1:], keys[:-1])] // color_bound] = True
            slots[pair_first] = -1
            slots[pair_second] = -1
            is_merged = np.logical_not(is_refused)
            survivors = np.minimum(pair_first[is_merged], pair_second[is_merged])
            absorbed = np.maximum(pair_first[is_merged], pair_second[is_merged])
            names[absorbed] = survivors
            components[active_nodes] = names[components[active_nodes]]
            first, second = names[first], names[second]
            names[absorbed] = absorbed
            refused_first = pair_first[is_refused]
            refused_second = pair_second[is_refused]
            partners[refused_first] = refused_second
            partners[refused_second] = refused_first
            is_kept = np.logical_and(
                np.not_equal(first, second), np.not_equal(partners[first], second)
            )
            partners[refused_first] = -1
            partners[refused_second] = -1
            ranks, first, second = ranks[is_kept], first[is_kept], second[is_kept]
            has_edge[first] = True
            has_edge[second] = True
            active_nodes = active_nodes[has_edge[components[active_nodes]]]
            has_edge[first] = False
            has_edge[second] = False
        return self._dense_labels(components)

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
