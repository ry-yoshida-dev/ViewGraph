# ViewGraph

## Overview

A view graph has images as nodes and matched image pairs as edges. This package builds feature tracks from the matches, finds connected components, and selects maximum spanning forests, as the first stages of structure from motion need.

Edges take keypoint indices only, so any feature detector works. Each edge carries a two-view geometry of a type the caller chooses, such as a relative pose, or None. Track building and graph algorithms are vectorized with NumPy: ten million matches join into tracks in under two seconds.

A track that has two keypoints in the same image comes from a wrong match. `TrackBuilder` handles it by an `InconsistentTrackPolicy`:

| Policy | Effect |
|---|---|
| `DISCARD_TRACK` (default) | Removes the whole track |
| `DISCARD_CONFLICTING_OBSERVATIONS` | Removes the observations in images seen more than once |
| `KEEP` | Keeps every observation |

## Installation

```bash
pip install git+https://github.com/ry-yoshida-dev/ViewGraph.git
```

## Usage

```python
import numpy as np

from view_graph import ImagePair, TrackBuilder, ViewGraph

# Keypoint indices matched between images: column 0 in the first image, column 1 in the second.
graph = ViewGraph(
    image_count=4,
    pairs=[
        ImagePair(0, 1, np.array([[0, 3], [1, 4], [2, 5]]), None),
        ImagePair(1, 2, np.array([[3, 7], [4, 8]]), None),
        ImagePair(2, 3, np.array([[9, 0]]), None),
    ],
)
strong = graph.filtered(graph.match_counts >= 2)
print([component.tolist() for component in strong.components()])  # [[0, 1, 2], [3]]
print(graph.maximum_spanning_forest().pair_count)  # 3

tracks = TrackBuilder(minimum_length=2).build(graph)
print(tracks.lengths)  # [3 3 2 2]
print(tracks.observations(0))  # (array([0, 1, 2]), array([0, 3, 7]))
print(tracks.track_indices_of(1, [3, 5, 6]))  # [ 0  2 -1]
```
