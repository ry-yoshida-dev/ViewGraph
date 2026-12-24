import numpy as np

from view_graph.track_layout import TrackLayout


def test_grouping_sorts_by_track_then_node() -> None:
    layout = TrackLayout.grouping(np.array([0, 1, 0, 2, 1, 0], dtype=np.int32))
    np.testing.assert_array_equal(layout.nodes, [0, 2, 5, 1, 4, 3])
    np.testing.assert_array_equal(layout.offsets, [0, 3, 5, 6])
    np.testing.assert_array_equal(layout.track_indices(), [0, 0, 0, 1, 1, 2])
    np.testing.assert_array_equal(layout.is_track_start, [1, 0, 0, 1, 0, 1])


def test_selected_drops_empty_tracks() -> None:
    layout = TrackLayout.grouping(np.array([0, 1, 0, 2, 1, 0]))
    kept = layout.selected(np.array([True, False, True, False, False, True]))
    np.testing.assert_array_equal(kept.nodes, [0, 5, 3])
    np.testing.assert_array_equal(kept.offsets, [0, 2, 3])


def test_spliced_merges_tracks_by_first_node() -> None:
    # Tracks {0, 4}, {1, 2, 6}, {3, 7}, {5}; the second is split into {1, 6}, {2}.
    layout = TrackLayout.grouping(np.array([0, 1, 1, 2, 0, 3, 1, 2]))
    replacement = TrackLayout.grouping(np.array([0, 1, 0])).renamed(np.array([1, 2, 6]))
    spliced = layout.spliced(np.array([False, True, False, False]), replacement)
    np.testing.assert_array_equal(spliced.nodes, [0, 4, 1, 6, 2, 3, 7, 5])
    np.testing.assert_array_equal(spliced.offsets, [0, 2, 4, 5, 7, 8])
