# ViewGraph

## Overview

A view graph has images as nodes and matched image pairs as edges. This package builds feature tracks from the matches, finds connected components, and selects maximum spanning forests, as the first stages of structure from motion need.

Edges take keypoint indices only, so any feature detector works. Each edge carries a two-view geometry of a type the caller chooses, such as a relative pose, or None. Track building and graph algorithms are vectorized with NumPy and run in linear time where possible, with radix sorts instead of comparison sorts: six million matches join into tracks in under a second.

A track that has two keypoints in the same image comes from a wrong match. `TrackBuilder` handles it by an `InconsistentTrackPolicy`:

| Policy | Effect |
|---|---|
| `DISCARD_TRACK` (default) | Removes the whole track |
| `DISCARD_CONFLICTING_OBSERVATIONS` | Removes the observations in images seen more than once |
| `KEEP` | Keeps every observation |
| `SPLIT_TRACK` | Rebuilds the track from its matches, most confident first, refusing any match that would see an image twice |

`SPLIT_TRACK` keeps every matched keypoint and cuts the wrong match when it is the least confident of its chain. A `MatchOrder` sets the confidence: `TRIANGLE_SUPPORT` (default) puts first the matches confirmed through a third image, `MATCH_SCORE` uses the pairs' `match_scores`, and `PAIR_MATCH_COUNT` the size of each pair. With 2 % wrong matches in a synthetic scene, `DISCARD_TRACK` keeps a third of the correct observations and `SPLIT_TRACK` with `TRIANGLE_SUPPORT` nearly all of them, with 0.02 % wrong observations instead of none.

## Installation

```bash
pip install git+https://github.com/ry-yoshida-dev/ViewGraph.git
```

## Usage

```python
import numpy as np

from view_graph import ImagePair, InconsistentTrackPolicy, TrackBuilder, ViewGraph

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

# Keypoint 0 of image 0 also matches keypoint 4 of image 1, so its track sees image 1 twice.
wrong = ViewGraph(2, [ImagePair(0, 1, np.array([[0, 3], [0, 4], [1, 5]]), None)])
print(TrackBuilder().build(wrong).track_count)  # 1
splitter = TrackBuilder(inconsistency_policy=InconsistentTrackPolicy.SPLIT_TRACK)
print(splitter.build(wrong).lengths)  # [2 2]
```
