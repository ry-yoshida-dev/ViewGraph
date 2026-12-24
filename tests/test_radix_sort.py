import numpy as np
import pytest

from view_graph.radix_sort import radix_argsort


@pytest.mark.parametrize(
    ("length", "key_bound"), [(10, 5), (70_000, 3), (70_000, 2**20), (70_000, 2**40)]
)
def test_radix_argsort_is_a_stable_argsort(length: int, key_bound: int) -> None:
    keys = np.random.default_rng(0).integers(0, key_bound, length)
    np.testing.assert_array_equal(
        radix_argsort(keys, key_bound), np.argsort(keys, kind="stable")
    )


def test_radix_argsort_breaks_ties_by_a_given_order() -> None:
    generator = np.random.default_rng(1)
    primary = generator.integers(0, 50, 80_000).astype(np.int32)
    secondary = generator.integers(0, 3000, 80_000)
    order = radix_argsort(primary, 50, radix_argsort(secondary, 3000))
    np.testing.assert_array_equal(order, np.lexsort((secondary, primary)))


def test_radix_argsort_of_constant_keys() -> None:
    np.testing.assert_array_equal(radix_argsort(np.zeros(4, np.int64), 1), np.arange(4))
    assert radix_argsort(np.empty(0, np.int64), 0).shape == (0,)
