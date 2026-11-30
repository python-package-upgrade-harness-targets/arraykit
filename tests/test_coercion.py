import numpy as np
import pytest

from arraykit import coerce_float64


def test_integers_become_float64():
    out = coerce_float64([[1, 2], [3, 4]])
    assert out.dtype == np.float64
    assert out.tolist() == [1.0, 2.0, 3.0, 4.0]


def test_float32_becomes_float64():
    assert coerce_float64(np.ones(2, dtype=np.float32)).dtype == np.float64


def test_complex_becomes_pairs():
    assert coerce_float64([1 + 2j, 3 - 4j]).tolist() == [1.0, 2.0, 3.0, -4.0]


def test_nan_raises():
    with pytest.raises(ValueError, match="NaN values detected"):
        coerce_float64([1.0, np.nan])


def test_nan_omitted():
    assert coerce_float64([1.0, np.nan, 3.0], nan_policy="omit").tolist() == [1.0, 3.0]
