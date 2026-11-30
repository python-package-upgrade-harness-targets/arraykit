import numpy as np
import pytest

from arraykit import categorical_mask

NAMES = ["age", "city", "income"]


def test_no_categorical_features():
    assert categorical_mask([0, 1], 3, NAMES) == [False, False]


def test_boolean_list():
    assert categorical_mask([0, 1], 3, NAMES, [False, True, False]) == [False, True]


def test_index_array():
    assert categorical_mask([0, 2], 3, NAMES, np.array([2])) == [False, True]


def test_names():
    assert categorical_mask([1, 2], 3, NAMES, ["city"]) == [True, False]


def test_float_array_rejected():
    with pytest.raises(ValueError, match="array-like of boolean"):
        categorical_mask([0], 3, NAMES, np.array([0.5]))


def test_input_array_is_not_modified():
    mask = np.array([True, False, False])
    assert categorical_mask([0], 3, NAMES, mask) == [True]
    assert mask.tolist() == [True, False, False]
