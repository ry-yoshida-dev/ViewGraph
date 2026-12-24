from dataclasses import dataclass
from itertools import combinations
from typing import cast

import numpy as np
import pytest
from array_type import BoolArray, IntegerArray

from view_graph import ImagePair, ViewGraph


@dataclass(frozen=True)
class Scene:
    """Images that see random subsets of points under shuffled keypoint numbers."""

    is_visible: BoolArray
    """Whether each image sees each point, with shape (N, P)."""
    keypoints: IntegerArray
    """Keypoint of each point in each image, with shape (N, P)."""

    @property
    def image_count(self) -> int:
        return len(self.is_visible)

    def matches(self, first: int, second: int) -> IntegerArray:
        shared = np.flatnonzero(
            np.logical_and(
                self.is_visible[first : first + 1], self.is_visible[second : second + 1]
            ).ravel()
        )
        return np.stack(
            [self.keypoints[first, shared], self.keypoints[second, shared]], axis=1
        )

    def graph(self) -> ViewGraph[None]:
        pairs = [
            ImagePair(first, second, self.matches(first, second), None)
            for first, second in combinations(range(self.image_count), 2)
        ]
        return ViewGraph(self.image_count, [pair for pair in pairs if pair.match_count])


def make_scene(image_count: int, point_count: int, seed: int) -> Scene:
    generator = np.random.default_rng(seed)
    is_visible = generator.random((image_count, point_count)) < 0.4
    keypoints = np.stack(
        [generator.permutation(point_count) for _ in range(image_count)]
    ).astype(np.int64)
    return Scene(is_visible, keypoints)


@pytest.fixture
def scene() -> Scene:
    return make_scene(6, 200, seed=0)


def random_graph(
    image_count: int, pair_count: int, match_count: int, keypoint_count: int, seed: int
) -> ViewGraph[None]:
    """Random pairs with random, not one-to-one, matches: many tracks conflict."""
    generator = np.random.default_rng(seed)
    candidates = np.stack(np.triu_indices(image_count, 1), axis=1)
    chosen = generator.choice(len(candidates), size=pair_count, replace=False)
    image_pairs = cast(list[list[int]], candidates[chosen].tolist())
    return ViewGraph(
        image_count,
        [
            ImagePair(
                first,
                second,
                generator.integers(0, keypoint_count, size=(match_count, 2)),
                None,
            )
            for first, second in image_pairs
        ],
    )
