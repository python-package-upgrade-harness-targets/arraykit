import numpy as np

from arraykit import local_flow, mean_flow


def blob(shape, center):
    grid = np.meshgrid(*[np.arange(n, dtype=float) for n in shape], indexing="ij")
    return np.exp(-sum((g - c) ** 2 for g, c in zip(grid, center)) / 20.0)


def test_flow_recovers_shift():
    flow = local_flow(blob((20, 24), (10.0, 12.0)), blob((20, 24), (10.1, 12.2)))
    assert flow.shape == (2, 20, 24)
    np.testing.assert_allclose(flow[:, 10, 12], [0.1, 0.2], atol=0.02)


def test_flow_of_a_volume():
    flow = local_flow(blob((8, 9, 10), (4.0, 4.0, 5.0)), blob((8, 9, 10), (4.1, 4.0, 4.9)))
    assert flow.shape == (3, 8, 9, 10)
    np.testing.assert_allclose(flow[:, 4, 4, 5], [0.1, 0.0, -0.1], atol=0.02)


def test_flat_images_do_not_move():
    assert not local_flow(np.ones((6, 7)), np.ones((6, 7))).any()


def test_mean_flow():
    moved = mean_flow(blob((20, 24), (10.0, 12.0)), blob((20, 24), (10.1, 12.0)))
    assert moved.shape == (2,)
    assert moved[0] > 0.05 and abs(moved[1]) < 0.01
