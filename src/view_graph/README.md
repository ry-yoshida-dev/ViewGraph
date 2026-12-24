# view_graph

## Overview

Graphs of images linked by feature matches, and the tracks of keypoints that the matches join.

## Components

| Component | Description |
|---|---|
| [image_pair.py](image_pair.py) | `ImagePair`: two images, their keypoint matches, and any two-view geometry |
| [view_graph.py](view_graph.py) | `ViewGraph`: pair lookup, neighbors, connected components, filtering, and maximum spanning forests |
| [tracks.py](tracks.py) | `Tracks`: observations of each track, and the track of a keypoint |
| [track_builder.py](track_builder.py) | `TrackBuilder`: joins matches into tracks |
| [inconsistent_track_policy.py](inconsistent_track_policy.py) | `InconsistentTrackPolicy`: handling of tracks with two keypoints in one image |
| [undirected_graph.py](undirected_graph.py) | `UndirectedGraph`: vectorized connected components and Borůvka spanning forests |
| [adjacency.py](adjacency.py) | `Adjacency`: neighbors of every node in compressed sparse row form |
| [radix_sort.py](radix_sort.py) | Stable linear-time argsort of bounded non-negative integer keys |
| [py.typed](py.typed) | Marker declaring the package as typed for static analysers |
