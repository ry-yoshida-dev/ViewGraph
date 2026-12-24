from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, IntegerArray

_INT64_LIMIT = int(np.iinfo(np.int64).max)
_DENSE_SIZE_FACTOR = 4
"""Largest size per flat index for which a presence map beats sorting."""


@dataclass(frozen=True, eq=False)
class KeypointSpace:
    """
    Flat numbering of the keypoints of all images.

    Keypoint ``k`` of image ``i`` has the flat index ``offsets[i] + k``, where
    each image spans its largest keypoint plus one numbers. Flat indices are
    ordered by image, then keypoint, and stay dense when keypoint indices are.

    Parameters
    ----------
    offsets : IntegerArray
        First flat index of each spanned image, then the size of the space, with
        shape (I + 1,).
    """

    offsets: IntegerArray

    @classmethod
    def spanning(cls, images: IntegerArray, keypoints: IntegerArray) -> KeypointSpace:
        """
        Return the smallest space holding the given keypoints.

        Parameters
        ----------
        images, keypoints : IntegerArray
            Non-negative image and keypoint indices with shape (n,). They are
            trusted, not checked.

        Raises
        ------
        ValueError
            If the space would have more than ``2**63 - 1`` flat indices.
        """
        image_count = int(np.max(images)) + 1 if len(images) > 0 else 0
        spans = np.zeros(image_count, dtype=np.int64)
        np.maximum.at(spans, images, np.add(keypoints, 1, dtype=np.int64))
        # The cumulative sum would wrap around silently: bound it in Python first.
        largest = int(np.max(spans)) if image_count > 0 else 0
        if largest * image_count > _INT64_LIMIT and sum(spans.tolist()) > _INT64_LIMIT:
            raise ValueError("Invalid keypoint indices: too large to number in int64.")
        offsets = np.zeros(image_count + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(spans)
        offsets.setflags(write=False)
        return cls(offsets)

    @property
    def image_count(self) -> int:
        """Return the number of spanned images I."""
        return len(self.offsets) - 1

    @property
    def size(self) -> int:
        """Return the number of flat indices."""
        return int(np.max(self.offsets))

    def flat_indices(
        self, images: IntegerArray, keypoints: IntegerArray
    ) -> IntegerArray:
        """
        Return the int64 flat index of keypoints inside the space.

        The keypoints are trusted to lie inside, as :meth:`contains` checks.
        """
        return np.add(self.offsets[images], keypoints, dtype=np.int64)

    def contains(self, images: IntegerArray, keypoints: IntegerArray) -> BoolArray:
        """Return whether each keypoint lies inside the space."""
        # Images past the space get the span 0 of a padding entry.
        spans = np.zeros(self.image_count + 1, dtype=np.int64)
        spans[:-1] = np.diff(self.offsets)
        return np.less(keypoints, spans[np.minimum(images, self.image_count)])

    def images_of(self, flat_indices: IntegerArray) -> IntegerArray:
        """Return the image of each flat index, as int64."""
        return np.searchsorted(self.offsets, flat_indices, side="right") - 1

    def distinct(
        self, flat_indices: IntegerArray, dtype: type[np.signedinteger]
    ) -> tuple[IntegerArray, IntegerArray]:
        """
        Return the rank of each flat index among the distinct ones.

        A presence map over the space does it in linear time when the space is at
        most a few times larger than the input, which dense keypoint indices
        guarantee; sparse spaces fall back to sorting.

        Parameters
        ----------
        flat_indices : IntegerArray
            Flat indices inside the space, of any shape.
        dtype : type[np.signedinteger]
            Integer type of the numbers. It must hold the distinct count.

        Returns
        -------
        tuple[IntegerArray, IntegerArray]
            Number of each input index, with its shape, and the ascending
            distinct flat indices.
        """
        if self.size > _DENSE_SIZE_FACTOR * flat_indices.size:
            distinct, numbers = np.unique(flat_indices, return_inverse=True)
            return numbers.astype(dtype).reshape(flat_indices.shape), distinct
        is_present: BoolArray = np.zeros(self.size, dtype=np.bool_)
        is_present[flat_indices] = True
        numbers = np.cumsum(is_present, dtype=dtype)
        numbers -= 1
        return numbers[flat_indices], np.flatnonzero(is_present)
