import numpy as np
import pytest

from arraykit import ParameterError, match_events


def test_nearest_event():
    matched = match_events(np.array([3, 42, 98, 14]), np.arange(0, 100, 10))
    assert matched.tolist() == [0, 4, 9, 1]


def test_exact_matches_only():
    matched = match_events(np.array([30, 10]), np.array([10, 20, 30]), left=False, right=False)
    assert matched.tolist() == [2, 0]


def test_exact_matches_rejects_missing_event():
    with pytest.raises(ParameterError, match="not contained"):
        match_events(np.array([10, 15]), np.array([10, 20]), left=False, right=False)


def test_empty_events():
    with pytest.raises(ParameterError, match="empty"):
        match_events(np.array([]), np.array([1]))
