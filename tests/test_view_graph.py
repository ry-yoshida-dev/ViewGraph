import numpy as np
import pytest

from view_graph import ImagePair, ViewGraph


def pair(first: int, second: int, match_count: int) -> ImagePair[str]:
    matches = np.tile(np.arange(match_count)[:, np.newaxis], (1, 2))
    return ImagePair(first, second, matches, f"{first}-{second}")


@pytest.fixture
def graph() -> ViewGraph[str]:
    # Components {0, 1, 2, 3}, {4, 5}, {6}, {7}.
    return ViewGraph(
        8,
        [
            pair(0, 1, 30),
            pair(2, 1, 10),
            pair(2, 3, 20),
            pair(0, 2, 25),
            pair(5, 4, 5),
        ],
    )


def test_graph_counts(graph: ViewGraph[str]) -> None:
    assert graph.pair_count == 5
    np.testing.assert_array_equal(graph.match_counts, [30, 10, 20, 25, 5])
    np.testing.assert_array_equal(graph.degrees, [2, 2, 3, 1, 1, 1, 0, 0])
    np.testing.assert_array_equal(
        graph.image_pairs, [[0, 1], [2, 1], [2, 3], [0, 2], [5, 4]]
    )


def test_pairs_are_found_in_either_order(graph: ViewGraph[str]) -> None:
    assert graph.has_pair(1, 2)
    assert graph.has_pair(2, 1)
    assert not graph.has_pair(1, 3)
    assert graph.pair_index(4, 5) == 4
    assert graph.pair(1, 2).geometry == "2-1"
    with pytest.raises(KeyError, match="images 1 and 3"):
        _ = graph.pair(1, 3)


def test_neighbors(graph: ViewGraph[str]) -> None:
    np.testing.assert_array_equal(graph.neighbors(2), [0, 1, 3])
    np.testing.assert_array_equal(graph.neighbors(6), np.empty(0))
    with pytest.raises(IndexError):
        _ = graph.neighbors(8)


def test_components_are_ordered_by_size(graph: ViewGraph[str]) -> None:
    np.testing.assert_array_equal(graph.component_labels(), [0, 0, 0, 0, 1, 1, 2, 3])
    components = graph.components()
    assert [component.tolist() for component in components] == [
        [0, 1, 2, 3],
        [4, 5],
        [6],
        [7],
    ]
    assert len(graph.components(minimum_size=2)) == 2
    with pytest.raises(ValueError, match="minimum size"):
        _ = graph.components(minimum_size=0)


def test_smaller_components_with_lower_images_come_later() -> None:
    graph = ViewGraph(5, [pair(0, 1, 1), pair(2, 3, 1), pair(3, 4, 1)])
    np.testing.assert_array_equal(graph.component_labels(), [1, 1, 0, 0, 0])


def test_filtered_keeps_selected_pairs(graph: ViewGraph[str]) -> None:
    strong = graph.filtered(graph.match_counts >= 20)
    assert [kept.geometry for kept in strong.pairs] == ["0-1", "2-3", "0-2"]
    assert strong.image_count == graph.image_count
    with pytest.raises(ValueError, match="boolean"):
        _ = graph.filtered(graph.match_counts)
    with pytest.raises(ValueError, match="boolean"):
        _ = graph.filtered([True])


def test_restricted_to_keeps_pairs_inside(graph: ViewGraph[str]) -> None:
    inside = graph.restricted_to([0, 1, 2, 5])
    assert [kept.geometry for kept in inside.pairs] == ["0-1", "2-1", "0-2"]
    with pytest.raises(ValueError, match="images"):
        _ = graph.restricted_to([8])


def test_maximum_spanning_forest(graph: ViewGraph[str]) -> None:
    forest = graph.maximum_spanning_forest()
    assert [kept.geometry for kept in forest.pairs] == ["0-1", "2-3", "0-2", "5-4"]
    np.testing.assert_array_equal(forest.component_labels(), graph.component_labels())
    by_weight = graph.maximum_spanning_forest([1.0, 9.0, 1.0, 1.0, 1.0])
    assert [kept.geometry for kept in by_weight.pairs] == ["0-1", "2-1", "2-3", "5-4"]


def test_empty_graph() -> None:
    graph: ViewGraph[None] = ViewGraph(0, [])
    assert graph.image_pairs.shape == (0, 2)
    assert graph.components() == []
    assert graph.maximum_spanning_forest().pair_count == 0


def test_graph_rejects_invalid_pairs() -> None:
    with pytest.raises(ValueError, match="image count"):
        _ = ViewGraph[str](-1, [])
    with pytest.raises(ValueError, match=r"\[0, 2\)"):
        _ = ViewGraph(2, [pair(0, 2, 1)])
    with pytest.raises(ValueError, match="already linked by pair 0"):
        _ = ViewGraph(3, [pair(0, 1, 1), pair(1, 0, 1)])
