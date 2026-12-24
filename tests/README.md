# tests

## Overview

Pytest suite for the `view_graph` package. Synthetic scenes have images that see random subsets of points under shuffled keypoint numbers.

## Components

| Component | Description |
|---|---|
| [conftest.py](conftest.py) | Synthetic scenes and their complete view graphs, and random graphs with conflicting matches |
| [test_image_pair.py](test_image_pair.py) | Pairs: stored matches and scores, and validation |
| [test_view_graph.py](test_view_graph.py) | Lookup, neighbors, components, filtering, spanning forests, and validation |
| [test_tracks.py](test_tracks.py) | Sorting, observations, lookups, filtering, and validation of tracks |
| [test_track_builder.py](test_track_builder.py) | Recovery of the points, chains of matches, minimum length, inconsistency policies, splitting by each match order, and agreement with the first implementation |
| [test_track_layout.py](test_track_layout.py) | Grouping, selection, and splicing of tracks |
| [test_keypoint_space.py](test_keypoint_space.py) | Flat numbering of keypoints, containment, and distinct ranks |
| [test_radix_sort.py](test_radix_sort.py) | Radix sorts against NumPy's stable sorts |
| [test_undirected_graph.py](test_undirected_graph.py) | Components against breadth-first search, forests against Kruskal's method, colorful components against the sequential greedy method, triangle counts, and adjacency |
