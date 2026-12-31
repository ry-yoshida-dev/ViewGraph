from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
from array_type import IntegerArray

from .radix_sort import radix_argsort


@dataclass(frozen=True, eq=False)
class Adjacency:
    """
    Neighbors of every node in compressed sparse row form.

    Parameters
    ----------
    offsets : IntegerArray
        Start of each node's neighbors in ``neighbors``, with shape (N + 1,).
    neighbors : IntegerArray
        Neighbors of node ``i`` at ``offsets[i]:offsets[i + 1]``, ascending, once
        per edge.
    """

    offsets: IntegerArray
    neighbors: IntegerArray

    @classmethod
    def from_edges(cls, node_count: int, edges: IntegerArray) -> Adjacency:
        """
        Build the adjacency of an undirected graph in linear time.

        Parameters
        ----------
        node_count : int
            Number of nodes N.
        edges : IntegerArray
            Node pairs in ``[0, N)`` with shape (E, 2). They are trusted, not
            checked. Self-loops are left out.

        Returns
        -------
        Adjacency
            Read-only adjacency of the graph.
        """
        is_link = np.not_equal(edges[:, 0], edges[:, 1])
        sources = np.concatenate([edges[is_link, 0], edges[is_link, 1]])
        targets = np.concatenate([edges[is_link, 1], edges[is_link, 0]])
        order = radix_argsort(sources, node_count, radix_argsort(targets, node_count))
        offsets = np.zeros(node_count + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(np.bincount(sources, minlength=node_count))
        neighbors = targets[order]
        offsets.setflags(write=False)
        neighbors.setflags(write=False)
        return cls(offsets, neighbors)

    @property
    def node_count(self) -> int:
        """Return the number of nodes N."""
        return len(self.offsets) - 1

    def get_neighbors(self, node: int) -> IntegerArray:
        """
        Return the neighbors of ``node``, ascending, as a read-only view.

        Raises
        ------
        IndexError
            If the node is outside ``[0, N)``.
        """
        if not 0 <= node < self.node_count:
            raise IndexError(
                f"Invalid node {node}: must lie in [0, {self.node_count})."
            )
        start, stop = cast(list[int], self.offsets[node : node + 2].tolist())
        return self.neighbors[start:stop]
