import pytest

from arraykit import auc


def test_auc_uneven_spacing():
    assert auc([0, 0.1, 0.5, 1], [0, 0.6, 0.8, 1]) == pytest.approx(0.76)


def test_auc_decreasing_x():
    assert auc([1, 0.5, 0], [1, 0.5, 0]) == pytest.approx(0.5)


def test_auc_rejects_unordered_x():
    with pytest.raises(ValueError, match="neither increasing nor decreasing"):
        auc([0, 2, 1], [0, 1, 2])


def test_auc_needs_two_points():
    with pytest.raises(ValueError, match="At least 2 points"):
        auc([1], [1])
