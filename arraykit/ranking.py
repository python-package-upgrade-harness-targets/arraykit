import numpy as np


def auc(x, y):
    """Area under a curve given by monotonic x and matching y, using the trapezoidal rule."""
    x = np.ravel(x)
    y = np.ravel(y)
    if x.shape != y.shape:
        raise ValueError("x and y must have the same length")

    if x.shape[0] < 2:
        raise ValueError(
            "At least 2 points are needed to compute area under curve, but x.shape = %s"
            % x.shape
        )

    direction = 1
    dx = np.diff(x)
    if np.any(dx < 0):
        if np.all(dx <= 0):
            direction = -1
        else:
            raise ValueError("x is neither increasing nor decreasing : {}.".format(x))

    area = direction * np.trapz(y, x)
    return area
