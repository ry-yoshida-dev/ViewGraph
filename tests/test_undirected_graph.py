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


def kruskal_edges(graph: UndirectedGraph, weights: FloatArray) -> list[int]:
    parents = list(range(graph.node_count))

    def root(node: int) -> int:
        while parents[node] != node:
            parents[node] = parents[parents[node]]
            node = parents[node]
        return node

    selected: list[int] = []
    edges = cast(list[list[int]], graph.edges.tolist())
    values = cast(list[float], weights.tolist())
    # sorted is stable, so ties go to the earlier edge.
    for index in sorted(range(graph.edge_count), key=lambda edge: -values[edge]):
        first, second = root(edges[index][0]), root(edges[index][1])
        if first != second:
            parents[max(first, second)] = min(first, second)
            selected.append(index)
    return sorted(selected)


def kruskal_weight(graph: UndirectedGraph, weights: FloatArray) -> float:
    return math.fsum(cast(list[float], weights[kruskal_edges(graph, weights)].tolist()))


@pytest.mark.parametrize("seed", range(5))
def test_component_labels_match_breadth_first_search(seed: int) -> None:
    graph = random_graph(seed, node_count=300, edge_count=220)
    np.testing.assert_array_equal(graph.component_labels(), breadth_first_labels(graph))


@pytest.mark.parametrize(
    ("node_count", "edge_count"), [(2000, 600), (2000, 1900), (2000, 8000)]
)
def test_component_labels_match_breadth_first_search_at_any_density(
    node_count: int, edge_count: int
) -> None:
    graph = random_graph(7, node_count, edge_count)
    labels = graph.component_labels()
    assert labels.dtype == np.int32
    np.testing.assert_array_equal(labels, breadth_first_labels(graph))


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


@pytest.mark.parametrize("seed", range(5))
def test_spanning_forest_matches_kruskal_exactly(seed: int) -> None:
    graph = random_graph(seed, node_count=400, edge_count=1500)
    # Few distinct weights force many ties, which must go to the earlier edge.
    weights = np.random.default_rng(seed + 200).integers(0, 4, 1500).astype(float)
    np.testing.assert_array_equal(
        graph.maximum_spanning_forest(weights), kruskal_edges(graph, weights)
    )


def test_spanning_forest_along_a_path_of_rising_weights() -> None:
    # Each component's best edge leads to the next component: long chains of
    # choices must contract in one round.
    edges = np.stack([np.arange(999), np.arange(1, 1000)], axis=1)
    graph = UndirectedGraph(1000, edges)
    np.testing.assert_array_equal(
        graph.maximum_spanning_forest(np.arange(999.0)), np.arange(999)
    )


def test_adjacency_lists_sorted_neighbors() -> None:
    graph = UndirectedGraph(5, np.array([[3, 1], [0, 3], [1, 1], [3, 2], [0, 3]]))
    adjacency = graph.adjacency()
    np.testing.assert_array_equal(adjacency.offsets, [0, 2, 3, 4, 8, 8])
    np.testing.assert_array_equal(adjacency.get_neighbors(3), [0, 0, 1, 2])
    np.testing.assert_array_equal(adjacency.get_neighbors(1), [3])
    assert adjacency.get_neighbors(4).shape == (0,)
    with pytest.raises(IndexError):
        _ = adjacency.get_neighbors(5)


@pytest.mark.parametrize("seed", range(4))
def test_edge_triangle_counts_match_neighbor_intersections(seed: int) -> None:
    graph = random_graph(seed, node_count=60, edge_count=400)
    neighbors: list[set[int]] = [set() for _ in range(graph.node_count)]
    edges = cast(list[list[int]], graph.edges.tolist())
    for first, second in edges:
        if first != second:
            neighbors[first].add(second)
            neighbors[second].add(first)
    expected = [
        len(neighbors[first] & neighbors[second]) if first != second else 0
        for first, second in edges
    ]
    np.testing.assert_array_equal(graph.edge_triangle_counts(), expected)


def test_edge_triangle_counts_of_a_square_with_a_diagonal() -> None:
    graph = UndirectedGraph(
        4, np.array([[0, 1], [1, 2], [2, 3], [3, 0], [0, 2], [2, 0], [1, 1]])
    )
    np.testing.assert_array_equal(graph.edge_triangle_counts(), [1, 1, 1, 1, 2, 2, 0])
    empty = UndirectedGraph(0, np.empty((0, 2), dtype=np.int64))
    assert empty.edge_triangle_counts().shape == (0,)


def greedy_colorful_labels(
    graph: UndirectedGraph, colors: IntegerArray, weights: FloatArray
) -> IntegerArray:
    """Merge edges one at a time, heaviest first, refusing shared colors."""
    parents = list(range(graph.node_count))
    palettes = [{color} for color in cast(list[int], colors.tolist())]

    def root(node: int) -> int:
        while parents[node] != node:
            node = parents[node]
        return node

    edges = cast(list[list[int]], graph.edges.tolist())
    values = cast(list[float], weights.tolist())
    for index in sorted(range(graph.edge_count), key=lambda edge: -values[edge]):
        first, second = root(edges[index][0]), root(edges[index][1])
        if first != second and not palettes[first] & palettes[second]:
            parents[max(first, second)] = min(first, second)
            palettes[min(first, second)] |= palettes[max(first, second)]
    roots = np.array([root(node) for node in range(graph.node_count)])
    return np.unique(roots, return_inverse=True)[1]


@pytest.mark.parametrize("seed", range(8))
def test_colorful_components_match_the_sequential_greedy_method(seed: int) -> None:
    generator = np.random.default_rng(seed)
    graph = random_graph(seed, node_count=300, edge_count=500)
    colors = generator.integers(0, 12, 300)
    # Few distinct weights force many ties, which must go to the earlier edge.
    weights = generator.integers(0, 5, 500).astype(float)
    labels = graph.colorful_component_labels(colors, weights)
    np.testing.assert_array_equal(
        labels, greedy_colorful_labels(graph, colors, weights)
    )
    slots = labels.astype(np.int64) * 12 + colors
    assert len(np.unique(slots)) == len(slots)


def test_colorful_components_keep_components_without_repeated_colors() -> None:
    graph = random_graph(3, node_count=200, edge_count=150)
    labels = graph.colorful_component_labels(np.arange(200), np.ones(150))
    np.testing.assert_array_equal(labels, graph.component_labels())


def test_colorful_components_refuse_the_lightest_bridge() -> None:
    # Path 0 - 1 - 2 - 3 where nodes 0 and 3 share a color: the lightest edge
    # (1, 2) is the one refused.
    graph = UndirectedGraph(4, np.array([[0, 1], [1, 2], [2, 3]]))
    labels = graph.colorful_component_labels([0, 1, 2, 0], [3.0, 1.0, 2.0])
    np.testing.assert_array_equal(labels, [0, 0, 1, 1])
    labels = graph.colorful_component_labels([5, 10**12, 7, 5], [1.0, 3.0, 2.0])
    np.testing.assert_array_equal(labels, [0, 1, 1, 1])


def test_colorful_components_reject_invalid_colors() -> None:
    graph = UndirectedGraph(2, np.array([[0, 1]]))
    with pytest.raises(ValueError, match="colors"):
        _ = graph.colorful_component_labels([0], [1.0])
    with pytest.raises(ValueError, match="colors"):
        _ = graph.colorful_component_labels([0, -1], [1.0])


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
    labels = graph.colorful_component_labels(np.empty(0, np.int64), np.empty(0))
    assert labels.shape == (0,)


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


def test_adjacency_is_read_only() -> None:
    adjacency = UndirectedGraph(3, np.array([[0, 1], [1, 2]])).adjacency()
    assert adjacency.node_count == 3
    assert not adjacency.offsets.flags.writeable
    assert not adjacency.get_neighbors(1).flags.writeable


def test_edge_triangle_counts_reject_more_nodes_than_pair_keys() -> None:
    graph = UndirectedGraph(2**32, np.array([[0, 1]]))
    with pytest.raises(ValueError, match="too many"):
        _ = graph.edge_triangle_counts()
