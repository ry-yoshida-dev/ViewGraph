from __future__ import annotations

import numpy as np
from array_type import IntegerArray

_DIGIT_BITS = 16
"""Bits per radix pass: NumPy sorts 16-bit keys stably by counting, in linear time."""
_MINIMUM_RADIX_LENGTH = 1 << _DIGIT_BITS
"""Shortest input for which counting passes beat a comparison sort."""


def radix_argsort(
    keys: IntegerArray, key_bound: int, order: IntegerArray | None = None
) -> IntegerArray:
    """
    Sort non-negative integer keys stably in linear time.

    Least-significant-digit radix sort: one stable counting pass per 16 bits of
    ``key_bound``, so dense keys such as labels or flat indices sort in
    ``O(n * ceil(log2(key_bound) / 16))`` instead of ``O(n log n)``.

    Parameters
    ----------
    keys : IntegerArray
        Keys in ``[0, key_bound)`` with shape (n,). They are trusted, not checked.
    key_bound : int
        Exclusive upper bound of the keys.
    order : IntegerArray, optional
        Permutation of ``range(n)`` that breaks ties: equal keys keep their
        relative order in it. Defaults to ascending positions. Sorting by a
        secondary key first and passing the result here sorts lexicographically.

    Returns
    -------
    IntegerArray
        Permutation ``p`` of ``order`` with ``keys[p]`` ascending.
    """
    permutation = np.arange(len(keys)) if order is None else order
    if key_bound <= 1:
        return permutation
    if len(keys) < _MINIMUM_RADIX_LENGTH:
        return permutation[np.argsort(keys[permutation], kind="stable")]
    for shift in range(0, (key_bound - 1).bit_length(), _DIGIT_BITS):
        # The unsafe cast keeps the low 16 bits, which NumPy sorts by counting.
        digits = np.right_shift(keys[permutation], shift).astype(np.uint16)
        permutation = permutation[np.argsort(digits, kind="stable")]
    return permutation
