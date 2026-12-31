from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import cast

import numpy as np
import numpy.typing as npt
from array_type import BoolArray, IntegerArray

from .adjacency import Adjacency
from .image_pair import ImagePair
from .undirected_graph import UndirectedGraph


@dataclass(frozen=True, eq=False)
class ViewGraph[G]:
    """
    Images as nodes and matched image pairs as edges.

    Parameters
    ----------
    image_count : int
        Number of images N. Images without pairs are isolated nodes.
    pairs : Sequence[ImagePair[G]]
        Matched image pairs. Each unordered pair of images appears at most once.

    Raises
    ------
    ValueError
        If the image count is negative, a pair refers to an image outside
        ``[0, N)``, or two pairs link the same images.
    """

    image_count: int
    pairs: Sequence[ImagePair[G]]
    _pair_index: dict[tuple[int, int], int] = field(
        init=False, repr=False, default_factory=dict[tuple[int, int], int]
    )
    _image_pairs: IntegerArray = field(
        init=False, repr=False, default_factory=lambda: np.empty((0, 2), np.int64)
    )

    def __post_init__(self) -> None:
        """Validate the pairs and index them by their images."""
        if self.image_count < 0:
            raise ValueError(
                f"Invalid image count: must not be negative, got {self.image_count}."
            )
        pairs = tuple(self.pairs)
        pair_index: dict[tuple[int, int], int] = {}
        for index, pair in enumerate(pairs):
            if max(pair.images) >= self.image_count:
                raise ValueError(
                    f"Invalid pair {index}: images {pair.images} must lie in [0, {self.image_count})."
                )
            key = self._key(pair.first_image, pair.second_image)
            if key in pair_index:
                raise ValueError(
                    f"Invalid pair {index}: images {pair.images} are already linked by pair {pair_index[key]}."
                )
            pair_index[key] = index
        image_pairs = np.array([pair.images for pair in pairs], dtype=np.int64)
        image_pairs = image_pairs.reshape(-1, 2)
        image_pairs.setflags(write=False)
        object.__setattr__(self, "pairs", pairs)
        object.__setattr__(self, "_pair_index", pair_index)
        object.__setattr__(self, "_image_pairs", image_pairs)

    @property
    def pair_count(self) -> int:
        """Return the number of pairs E."""
        return len(self.pairs)

    @property
    def image_pairs(self) -> IntegerArray:
        """Return the first and second image of each pair, with shape (E, 2)."""
        return self._image_pairs

    @property
    def match_counts(self) -> IntegerArray:
        """Return the number of matches of each pair, with shape (E,)."""
        return np.array([pair.match_count for pair in self.pairs], dtype=np.int64)

    @property
    def degrees(self) -> IntegerArray:
        """Return the number of pairs each image belongs to, with shape (N,)."""
        counts = np.bincount(self.image_pairs.ravel(), minlength=self.image_count)
        return cast(IntegerArray, counts.astype(np.int64))

    def has_pair(self, first_image: int, second_image: int) -> bool:
        """Return whether a pair links the two images, in either order."""
        return self._key(first_image, second_image) in self._pair_index

    def pair_index(self, first_image: int, second_image: int) -> int:
        """
        Return the index of the pair linking the two images, in either order.

        Raises
        ------
        KeyError
            If no pair links the images.
        """
        key = self._key(first_image, second_image)
        if key not in self._pair_index:
            raise KeyError(f"No pair links images {first_image} and {second_image}.")
        return self._pair_index[key]

    def pair(self, first_image: int, second_image: int) -> ImagePair[G]:
        """
        Return the pair linking the two images, in either order.

        The pair keeps its stored direction: compare its ``first_image`` with the
        request before reading its matches or geometry.

        Raises
        ------
        KeyError
            If no pair links the images.
        """
        return self.pairs[self.pair_index(first_image, second_image)]

    def neighbors(self, image: int) -> IntegerArray:
        """
        Return the images paired with ``image``, in ascending order.

        The adjacency of all images is built once, in linear time, on the first
        call; each call then returns a read-only int64 view.

        Raises
        ------
        IndexError
            If the image is outside ``[0, N)``.
        """
        if not 0 <= image < self.image_count:
            raise IndexError(
                f"Invalid image {image}: must lie in [0, {self.image_count})."
            )
        return self._adjacency.get_neighbors(image)

    def component_labels(self) -> IntegerArray:
        """
        Label the connected components of images.

        Returns
        -------
        IntegerArray
            Component of each image with shape (N,). Component 0 is the largest;
            components of equal size are ordered by their smallest image.
        """
        labels = self._graph().component_labels()
        sizes = np.bincount(labels)
        ranks = np.empty(len(sizes), dtype=np.int64)
        ranks[np.argsort(-sizes, kind="stable")] = np.arange(len(sizes))
        return ranks[labels]

    def components(self, minimum_size: int = 1) -> list[IntegerArray]:
        """
        Return the images of each connected component, largest first.

        Parameters
        ----------
        minimum_size : int, default 1
            Smallest number of images of a returned component. Use 2 to leave out
            isolated images.

        Returns
        -------
        list[IntegerArray]
            Ascending image indices of each component, ordered as
            :meth:`component_labels`.

        Raises
        ------
        ValueError
            If the minimum size is less than 1.
        """
        if minimum_size < 1:
            raise ValueError(
                f"Invalid minimum size: must be at least 1, got {minimum_size}."
            )
        labels = self.component_labels()
        order = np.argsort(labels, kind="stable")
        boundaries = np.flatnonzero(np.diff(labels[order])) + 1
        groups = np.split(order, boundaries) if self.image_count > 0 else []
        return [
            group.astype(np.int64) for group in groups if len(group) >= minimum_size
        ]

    def filtered(self, is_kept: npt.ArrayLike) -> ViewGraph[G]:
        """
        Keep the pairs selected by a mask, such as ``graph.match_counts >= 15``.

        Parameters
        ----------
        is_kept : array_like
            Whether to keep each pair, with shape (E,).

        Raises
        ------
        ValueError
            If the mask is not boolean with shape (E,).
        """
        mask: BoolArray = np.asarray(is_kept)
        if mask.shape != (self.pair_count,) or (
            mask.size > 0 and mask.dtype != np.bool_
        ):
            raise ValueError(
                f"Invalid mask: must be boolean with shape ({self.pair_count},), got {mask.dtype} with shape {mask.shape}."
            )
        return self._with_pairs(np.flatnonzero(mask))

    def restricted_to(self, images: npt.ArrayLike) -> ViewGraph[G]:
        """
        Keep the pairs whose images are both in ``images``.

        Image indices are unchanged; the other images become isolated.

        Raises
        ------
        ValueError
            If an image is outside ``[0, N)``.
        """
        kept = UndirectedGraph.index_array(images, self.image_count, "images")
        is_kept_image: BoolArray = np.zeros(self.image_count, dtype=np.bool_)
        is_kept_image[kept] = True
        is_inside = is_kept_image[self.image_pairs]
        return self._with_pairs(
            np.flatnonzero(np.logical_and(is_inside[:, 0], is_inside[:, 1]))
        )

    def maximum_spanning_forest(
        self, weights: npt.ArrayLike | None = None
    ) -> ViewGraph[G]:
        """
        Keep the pairs of a maximum-weight spanning forest.

        Parameters
        ----------
        weights : array_like, optional
            Weight of each pair with shape (E,), such as inlier counts or
            triangulation angles. Defaults to the match counts. Ties go to the
            earlier pair.

        Returns
        -------
        ViewGraph[G]
            A graph with the same components and no cycles.

        Raises
        ------
        ValueError
            If the weights do not have shape (E,) or are not finite.
        """
        values = self.match_counts if weights is None else weights
        return self._with_pairs(self._graph().maximum_spanning_forest(values))

    @cached_property
    def _adjacency(self) -> Adjacency:
        return Adjacency.from_edges(self.image_count, self.image_pairs)

    def _graph(self) -> UndirectedGraph:
        return UndirectedGraph(self.image_count, self.image_pairs)

    def _with_pairs(self, indices: IntegerArray) -> ViewGraph[G]:
        return ViewGraph(
            self.image_count,
            [self.pairs[index] for index in cast(list[int], indices.tolist())],
        )

    @staticmethod
    def _key(first_image: int, second_image: int) -> tuple[int, int]:
        return (min(first_image, second_image), max(first_image, second_image))
