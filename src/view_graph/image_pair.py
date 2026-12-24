from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import IntegerArray


@dataclass(frozen=True, eq=False)
class ImagePair[G]:
    """
    Two images linked by feature matches, with their two-view geometry.

    Parameters
    ----------
    first_image, second_image : int
        Indices of the two images. They must differ.
    matches : array_like
        Keypoint indices with shape (K, 2): column 0 indexes keypoints of the
        first image and column 1 keypoints of the second.
    geometry : G
        Two-view geometry of the pair in the direction first to second, of any
        type the caller chooses (e.g., a relative pose with an inlier count), or
        None when the pair carries none.

    Raises
    ------
    ValueError
        If an image index is negative, the images are the same, or the matches
        are not non-negative integers with shape (K, 2).
    """

    first_image: int
    second_image: int
    matches: IntegerArray
    geometry: G

    def __post_init__(self) -> None:
        """Validate the pair and store a read-only copy of the matches."""
        if self.first_image < 0 or self.second_image < 0:
            raise ValueError(
                f"Invalid images: must not be negative, got ({self.first_image}, {self.second_image})."
            )
        if self.first_image == self.second_image:
            raise ValueError(
                f"Invalid images: must differ, got {self.first_image} twice."
            )
        array = np.asarray(self.matches)
        if array.ndim != 2 or array.shape[-1] != 2:
            raise ValueError(
                f"Invalid matches: must have shape (K, 2), got shape {array.shape}."
            )
        if array.size > 0 and not np.issubdtype(array.dtype, np.integer):
            raise ValueError("Invalid matches: must be integers.")
        matches = np.array(array, dtype=np.int64, copy=True)
        if np.any(np.less(matches, 0)):
            raise ValueError("Invalid matches: must not be negative.")
        matches.setflags(write=False)
        object.__setattr__(self, "matches", matches)

    @property
    def images(self) -> tuple[int, int]:
        """Return the first and second image indices."""
        return (self.first_image, self.second_image)

    @property
    def match_count(self) -> int:
        """Return the number of matches K."""
        return len(self.matches)
