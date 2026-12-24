import numpy as np
import pytest

from view_graph import ImagePair


def test_pair_stores_read_only_matches() -> None:
    pair = ImagePair(2, 5, np.array([[0, 3], [1, 4]]), "geometry")
    assert pair.images == (2, 5)
    assert pair.match_count == 2
    assert pair.matches.dtype == np.int64
    assert not pair.matches.flags.writeable
    assert pair.geometry == "geometry"


def test_pair_accepts_no_matches() -> None:
    pair = ImagePair(0, 1, np.empty((0, 2), dtype=np.int64), None)
    assert pair.match_count == 0


@pytest.mark.parametrize(
    ("first", "second", "matches", "message"),
    [
        (-1, 1, [[0, 0]], "negative"),
        (3, 3, [[0, 0]], "differ"),
        (0, 1, [0, 1], "shape"),
        (0, 1, [[0.5, 1.0]], "integers"),
        (0, 1, [[0, -1]], "negative"),
    ],
)
def test_pair_rejects_invalid_input(
    first: int, second: int, matches: list[int] | list[list[float]], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _ = ImagePair(first, second, np.asarray(matches), None)
