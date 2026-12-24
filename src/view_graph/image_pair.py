from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import FloatArray, IntegerArray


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
    match_scores : array_like, optional
        Confidence of each match with shape (K,), higher for more reliable
        matches, such as a matcher's score or a negated descriptor distance.
        ``MatchOrder.MATCH_SCORE`` splits inconsistent tracks in this order.

    Raises
    ------
    ValueError
        If an image index is negative, the images are the same, the matches are
        not non-negative integers with shape (K, 2), or the scores are not finite
        with shape (K,).
    """

    first_image: int
    second_image: int
    matches: IntegerArray
    geometry: G
    match_scores: FloatArray | None = None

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
        if self.match_scores is not None:
            scores = np.array(self.match_scores, dtype=np.float64, copy=True)
            if scores.shape != (len(matches),):
                raise ValueError(
                    f"Invalid match scores: must have shape ({len(matches)},), got shape {scores.shape}."
                )
            if not np.all(np.isfinite(scores)):
                raise ValueError("Invalid match scores: must be finite.")
            scores.setflags(write=False)
            object.__setattr__(self, "match_scores", scores)

    @property
    def images(self) -> tuple[int, int]:
        """Return the first and second image indices."""
        return (self.first_image, self.second_image)

    @property
    def match_count(self) -> int:
        """Return the number of matches K."""
        return len(self.matches)
