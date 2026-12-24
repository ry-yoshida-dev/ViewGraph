# tests

## Overview

Pytest suite for the `view_graph` package. Synthetic scenes have images that see random subsets of points under shuffled keypoint numbers.

## Components

| Component | Description |
|---|---|
| [conftest.py](conftest.py) | Synthetic scenes and their complete view graphs |
| [test_image_pair.py](test_image_pair.py) | Pairs: stored matches and validation |
| [test_view_graph.py](test_view_graph.py) | Lookup, neighbors, components, filtering, spanning forests, and validation |
| [test_tracks.py](test_tracks.py) | Sorting, observations, lookups, filtering, and validation of tracks |
| [test_track_builder.py](test_track_builder.py) | Recovery of the points, chains of matches, minimum length, and inconsistency policies |
| [test_undirected_graph.py](test_undirected_graph.py) | Components against breadth-first search, forests against Kruskal's method, and adjacency |
