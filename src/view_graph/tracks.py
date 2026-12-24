from __future__ import annotations

from dataclasses import dataclass, field
from typing import cast

import numpy as np
import numpy.typing as npt
from array_type import BoolArray, IntegerArray

from .keypoint_space import KeypointSpace
from .radix_sort import radix_argsort
from .track_layout import TrackLayout


def _empty() -> IntegerArray:
    return np.empty(0, dtype=np.int64)


@dataclass(frozen=True, eq=False)
class Tracks:
    """
    Keypoints of several images that observe the same scene point.

    Observations are stored sorted by track, then image, then keypoint, as
    read-only int64 arrays. Construction sorts and indexes them in linear time
    with radix sorts; lookups of keypoints are binary searches.

    Parameters
    ----------
    image_indices, keypoint_indices : array_like
        Image and keypoint of each observation, with shape (O,). Each keypoint of
        an image belongs to at most one track.
    track_indices : array_like
        Track of each observation, with shape (O,). The tracks are numbered
        ``0, ..., T - 1``, each with at least one observation.

    Raises
    ------
    ValueError
        If the shapes differ, an index is negative or not an integer, a keypoint
        is in two observations, or a track number is unused.
    """

    image_indices: IntegerArray
    keypoint_indices: IntegerArray
    track_indices: IntegerArray
    _offsets: IntegerArray = field(init=False, repr=False, default_factory=_empty)
    _space: KeypointSpace = field(
        init=False,
        repr=False,
        default_factory=lambda: KeypointSpace(np.zeros(1, dtype=np.int64)),
    )
    _keys: IntegerArray = field(init=False, repr=False, default_factory=_empty)
    _key_order: IntegerArray = field(init=False, repr=False, default_factory=_empty)

    def __post_init__(self) -> None:
        """Validate and sort the observations, and index them for lookups."""
        images = self._observation_indices(self.image_indices, "image indices")
        count = len(images)
        keypoints = self._observation_indices(
            self.keypoint_indices, "keypoint indices", count
        )
        tracks = self._observation_indices(self.track_indices, "track indices", count)
        track_count = int(np.max(tracks)) + 1 if count > 0 else 0
        lengths = np.bincount(tracks, minlength=track_count)
        if np.any(np.equal(lengths, 0)):
            raise ValueError(
                "Invalid track indices: every track in [0, T) must have an observation."
            )
        space = KeypointSpace.spanning(images, keypoints)
        keys = space.flat_indices(images, keypoints)
        # Sorting by flat index, then stably by track, sorts by (track, image,
        # keypoint) and yields the lookup order on the way.
        key_order = radix_argsort(keys, space.size)
        sorted_keys = keys[key_order]
        if np.any(np.equal(sorted_keys[1:], sorted_keys[:-1])):
            raise ValueError(
                "Invalid observations: a keypoint of an image is observed twice."
            )
        order = radix_argsort(tracks, track_count, key_order)
        positions = np.empty(count, dtype=np.int64)
        positions[order] = np.arange(count)
        offsets = np.zeros(track_count + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(lengths)
        self._store(
            images[order],
            keypoints[order],
            tracks[order],
            offsets,
            space,
            sorted_keys,
            positions[key_order],
        )

    @classmethod
    def from_layout(
        cls,
        layout: TrackLayout,
        space: KeypointSpace,
        node_flat: IntegerArray,
        node_images: IntegerArray,
    ) -> Tracks:
        """
        Build tracks from keypoints grouped by a layout, in linear time.

        The inputs are trusted, not checked: :class:`TrackBuilder` produces them
        sorted and valid, so no sort is repeated.

        Parameters
        ----------
        layout : TrackLayout
            Nodes grouped into tracks, each track ascending.
        space : KeypointSpace
            Space of the keypoints.
        node_flat : IntegerArray
            Ascending distinct flat index of each node, with shape (N,).
        node_images : IntegerArray
            Image of each node, with shape (N,).
        """
        # Nodes are numbered in flat order, so the observed nodes in ascending
        # order are the lookup keys, found by scattering instead of sorting.
        positions = np.full(len(node_flat), -1, dtype=np.int64)
        positions[layout.nodes] = np.arange(len(layout.nodes))
        is_observed = np.greater_equal(positions, 0)
        images = node_images[layout.nodes]
        return cls._from_sorted(
            images,
            node_flat[layout.nodes] - space.offsets[images],
            layout.track_indices(),
            layout.offsets,
            space,
            node_flat[is_observed],
            positions[is_observed],
        )

    @classmethod
    def _from_sorted(
        cls,
        image_indices: IntegerArray,
        keypoint_indices: IntegerArray,
        track_indices: IntegerArray,
        offsets: IntegerArray,
        space: KeypointSpace,
        keys: IntegerArray,
        key_order: IntegerArray,
    ) -> Tracks:
        # Trusted construction for data already sorted, indexed, and valid, which
        # the builder and filters produce in linear time without a second sort.
        tracks = object.__new__(cls)
        tracks._store(
            image_indices,
            keypoint_indices,
            track_indices,
            offsets,
            space,
            keys,
            key_order,
        )
        return tracks

    def _store(
        self,
        image_indices: IntegerArray,
        keypoint_indices: IntegerArray,
        track_indices: IntegerArray,
        offsets: IntegerArray,
        space: KeypointSpace,
        keys: IntegerArray,
        key_order: IntegerArray,
    ) -> None:
        arrays = {
            "image_indices": image_indices,
            "keypoint_indices": keypoint_indices,
            "track_indices": track_indices,
            "_offsets": offsets,
            "_keys": keys,
            "_key_order": key_order,
        }
        for name, array in arrays.items():
            array.setflags(write=False)
            object.__setattr__(self, name, array)
        object.__setattr__(self, "_space", space)

    @property
    def observation_count(self) -> int:
        """Return the number of observations O."""
        return len(self.image_indices)

    @property
    def track_count(self) -> int:
        """Return the number of tracks T."""
        return len(self._offsets) - 1

    @property
    def lengths(self) -> IntegerArray:
        """Return the number of observations of each track, with shape (T,)."""
        return np.diff(self._offsets)

    def observations(self, track: int) -> tuple[IntegerArray, IntegerArray]:
        """
        Return the images and keypoints observing ``track``, sorted by image.

        Raises
        ------
        IndexError
            If the track is outside ``[0, T)``.
        """
        if not 0 <= track < self.track_count:
            raise IndexError(
                f"Invalid track {track}: must lie in [0, {self.track_count})."
            )
        start, stop = cast(list[int], self._offsets[track : track + 2].tolist())
        span = slice(start, stop)
        return (self.image_indices[span], self.keypoint_indices[span])

    def in_image(self, image: int) -> tuple[IntegerArray, IntegerArray]:
        """
        Return the keypoints of ``image`` that belong to tracks, and their tracks.

        Returns
        -------
        tuple[IntegerArray, IntegerArray]
            Ascending keypoint indices and the track of each.
        """
        if not 0 <= image < self._space.image_count:
            return (_empty(), _empty())
        bounds = np.searchsorted(self._keys, self._space.offsets[image : image + 2])
        start, stop = cast(list[int], bounds.tolist())
        found = self._key_order[start:stop]
        return (self.keypoint_indices[found], self.track_indices[found])

    def track_indices_of(
        self, image_indices: npt.ArrayLike, keypoint_indices: npt.ArrayLike
    ) -> IntegerArray:
        """
        Look up the track of keypoints.

        Parameters
        ----------
        image_indices, keypoint_indices : array_like
            Images and keypoints to look up, broadcast to a common shape.

        Returns
        -------
        IntegerArray
            Track of each keypoint, or -1 where it belongs to none.

        Raises
        ------
        ValueError
            If an index is negative or not an integer.
        """
        images, keypoints = np.broadcast_arrays(
            self._indices(image_indices, "image indices"),
            self._indices(keypoint_indices, "keypoint indices"),
        )
        result = np.full(images.shape, -1, dtype=np.int64)
        is_candidate = self._space.contains(images, keypoints)
        if len(self._keys) == 0 or not np.any(is_candidate):
            return result
        keys = self._space.flat_indices(images[is_candidate], keypoints[is_candidate])
        positions = np.minimum(np.searchsorted(self._keys, keys), len(self._keys) - 1)
        is_found = np.equal(self._keys[positions], keys)
        found = np.full(len(keys), -1, dtype=np.int64)
        found[is_found] = self.track_indices[self._key_order[positions[is_found]]]
        result[is_candidate] = found
        return result

    def filtered(self, is_kept: npt.ArrayLike) -> Tracks:
        """
        Keep the tracks selected by a mask, such as ``tracks.lengths >= 3``.

        The kept tracks are renumbered in their current order.

        Parameters
        ----------
        is_kept : array_like
            Whether to keep each track, with shape (T,).

        Raises
        ------
        ValueError
            If the mask is not boolean with shape (T,).
        """
        mask: BoolArray = np.asarray(is_kept)
        if mask.shape != (self.track_count,) or (
            mask.size > 0 and mask.dtype != np.bool_
        ):
            raise ValueError(
                f"Invalid mask: must be boolean with shape ({self.track_count},), got {mask.dtype} with shape {mask.shape}."
            )
        is_observation_kept = mask[self.track_indices]
        numbers = np.cumsum(mask) - 1
        positions = np.cumsum(is_observation_kept) - 1
        is_key_kept = is_observation_kept[self._key_order]
        offsets = np.zeros(int(np.count_nonzero(mask)) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(self.lengths[mask])
        return Tracks._from_sorted(
            self.image_indices[is_observation_kept],
            self.keypoint_indices[is_observation_kept],
            numbers[self.track_indices[is_observation_kept]],
            offsets,
            self._space,
            self._keys[is_key_kept],
            positions[self._key_order[is_key_kept]],
        )

    @staticmethod
    def _indices(values: npt.ArrayLike, name: str) -> IntegerArray:
        array = np.asarray(values)
        if array.size > 0 and not np.issubdtype(array.dtype, np.integer):
            raise ValueError(f"Invalid {name}: must be integers.")
        indices = np.array(array, dtype=np.int64, copy=True)
        if np.any(np.less(indices, 0)):
            raise ValueError(f"Invalid {name}: must not be negative.")
        return indices

    @staticmethod
    def _observation_indices(
        values: npt.ArrayLike, name: str, count: int | None = None
    ) -> IntegerArray:
        indices = Tracks._indices(values, name)
        expected = (len(indices),) if count is None and indices.ndim == 1 else (count,)
        if indices.shape != expected:
            raise ValueError(
                f"Invalid {name}: must have shape (O,) matching the image indices, got shape {indices.shape}."
            )
        return indices
