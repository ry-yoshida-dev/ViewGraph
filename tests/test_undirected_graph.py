import math
from collections import deque
from typing import cast

import numpy as np
import pytest
from array_type import FloatArray, IntegerArray

from view_graph.undirected_graph import UndirectedGraph


def random_graph(seed: int, node_count: int, edge_count: int) -> UndirectedGraph:
    generator = np.random.default_rng(seed)
    return UndirectedGraph(
        node_count, generator.integers(0, node_count, size=(edge_count, 2))
    )


def breadth_first_labels(graph: UndirectedGraph) -> IntegerArray:
    neighbors: list[list[int]] = [[] for _ in range(graph.node_count)]
    edges = cast(list[list[int]], graph.edges.tolist())
    for first, second in edges:
        neighbors[first].append(second)
        neighbors[second].append(first)
    labels = np.full(graph.node_count, -1, dtype=np.int64)
    count = 0
    for start in range(graph.node_count):
        if labels[start] >= 0:
            continue
        labels[start] = count
        queue = deque([start])
        while queue:
            node = queue.popleft()
            for neighbor in neighbors[node]:
                if labels[neighbor] < 0:
                    labels[neighbor] = count
                    queue.append(neighbor)
        count += 1
    return labels


def kruskal_weight(graph: UndirectedGraph, weights: FloatArray) -> float:
    parents = list(range(graph.node_count))

    def root(node: int) -> int:
        while parents[node] != node:
            parents[node] = parents[parents[node]]
            node = parents[node]
        return node

    total = 0.0
    edges = cast(list[list[int]], graph.edges.tolist())
    values = cast(list[float], weights.tolist())
    for index in sorted(range(graph.edge_count), key=lambda edge: -values[edge]):
        first, second = root(edges[index][0]), root(edges[index][1])
        if first != second:
            parents[max(first, second)] = min(first, second)
            total += values[index]
    return total


@pytest.mark.parametrize("seed", range(5))
def test_component_labels_match_breadth_first_search(seed: int) -> None:
    graph = random_graph(seed, node_count=300, edge_count=220)
    np.testing.assert_array_equal(graph.component_labels(), breadth_first_labels(graph))


def test_component_labels_follow_a_long_path() -> None:
    order = np.random.default_rng(0).permutation(5000)
    graph = UndirectedGraph(5000, np.stack([order[:-1], order[1:]], axis=1))
    np.testing.assert_array_equal(graph.component_labels(), np.zeros(5000))


@pytest.mark.parametrize("seed", range(5))
def test_spanning_forest_has_maximum_weight(seed: int) -> None:
    graph = random_graph(seed, node_count=120, edge_count=300)
    weights = np.random.default_rng(seed + 100).integers(0, 10, 300).astype(float)
    selected = graph.maximum_spanning_forest(weights)
    component_count = int(np.max(breadth_first_labels(graph))) + 1
    assert len(selected) == graph.node_count - component_count
    forest = UndirectedGraph(graph.node_count, graph.edges[selected])
    np.testing.assert_array_equal(
        forest.component_labels(), breadth_first_labels(graph)
    )
    assert math.fsum(cast(list[float], weights[selected].tolist())) == kruskal_weight(
        graph, weights
    )


def test_spanning_forest_breaks_ties_by_edge_order() -> None:
    graph = UndirectedGraph(3, np.array([[0, 1], [1, 2], [0, 2], [1, 1]]))
    np.testing.assert_array_equal(
        graph.maximum_spanning_forest([1.0, 1.0, 1.0, 5.0]), [0, 1]
    )
    np.testing.assert_array_equal(
        graph.maximum_spanning_forest([1.0, 1.0, 2.0, 5.0]), [0, 2]
    )


def test_empty_graph() -> None:
    graph = UndirectedGraph(0, np.empty((0, 2), dtype=np.int64))
    assert graph.component_labels().shape == (0,)
    assert graph.maximum_spanning_forest(np.empty(0)).shape == (0,)


@pytest.mark.parametrize(
    ("node_count", "edges", "message"),
    [
        (-1, [[0, 0]], "node count"),
        (3, [[0, 3]], r"\[0, 3\)"),
        (3, [0, 1], "shape"),
        (3, [[0.0, 1.0]], "integers"),
    ],
)
def test_graph_rejects_invalid_input(
    node_count: int, edges: list[int] | list[list[float]], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _ = UndirectedGraph(node_count, np.asarray(edges))


def test_spanning_forest_rejects_invalid_weights() -> None:
    graph = UndirectedGraph(2, np.array([[0, 1]]))
    with pytest.raises(ValueError, match="shape"):
        _ = graph.maximum_spanning_forest([1.0, 2.0])
    with pytest.raises(ValueError, match="finite"):
        _ = graph.maximum_spanning_forest([np.nan])
