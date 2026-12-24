from __future__ import annotations

from dataclasses import dataclass, field
from typing import cast

import numpy as np
import numpy.typing as npt
from array_type import BoolArray, IntegerArray


def _empty() -> IntegerArray:
    return np.empty(0, dtype=np.int64)


@dataclass(frozen=True, eq=False)
class Tracks:
    """
    Keypoints of several images that observe the same scene point.

    Observations are stored sorted by track, then image, then keypoint.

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
    _keys: IntegerArray = field(init=False, repr=False, default_factory=_empty)
    _key_order: IntegerArray = field(init=False, repr=False, default_factory=_empty)
    _stride: int = field(init=False, repr=False, default=1)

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
        order = np.lexsort((keypoints, images, tracks))
        images, keypoints, tracks = images[order], keypoints[order], tracks[order]
        stride = int(np.max(keypoints)) + 1 if count > 0 else 1
        keys = images * stride + keypoints
        key_order = np.argsort(keys, kind="stable")
        sorted_keys = keys[key_order]
        if np.any(np.equal(sorted_keys[1:], sorted_keys[:-1])):
            raise ValueError(
                "Invalid observations: a keypoint of an image is observed twice."
            )
        offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
        for array in (images, keypoints, tracks, offsets, sorted_keys, key_order):
            array.setflags(write=False)
        object.__setattr__(self, "image_indices", images)
        object.__setattr__(self, "keypoint_indices", keypoints)
        object.__setattr__(self, "track_indices", tracks)
        object.__setattr__(self, "_offsets", offsets)
        object.__setattr__(self, "_keys", sorted_keys)
        object.__setattr__(self, "_key_order", key_order)
        object.__setattr__(self, "_stride", stride)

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
        bounds = np.searchsorted(
            self._keys, [image * self._stride, (image + 1) * self._stride]
        )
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
        is_candidate = np.less(keypoints, self._stride)
        keys = images[is_candidate] * self._stride + keypoints[is_candidate]
        positions = np.minimum(
            np.searchsorted(self._keys, keys), max(len(self._keys) - 1, 0)
        )
        if len(self._keys) > 0:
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
        numbers = np.cumsum(mask) - 1
        is_observation_kept = mask[self.track_indices]
        return Tracks(
            self.image_indices[is_observation_kept],
            self.keypoint_indices[is_observation_kept],
            cast(IntegerArray, numbers[self.track_indices[is_observation_kept]]),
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
