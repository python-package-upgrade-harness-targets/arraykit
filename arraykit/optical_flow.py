from itertools import combinations_with_replacement

import numpy as np
from scipy import ndimage as ndi


def local_flow(reference_image, moving_image, radius=3):
    """One Lucas-Kanade step: the displacement field, shape (ndim, *image.shape), between two images."""
    dtype = reference_image.dtype
    ndim = reference_image.ndim
    size = 2 * radius + 1

    def filter_func(image):
        return ndi.uniform_filter(image, size=ndim * (size,), mode="mirror")

    # For each pixel location (i, j), the optical flow X = flow[:, i, j]
    # is the solution of the ndim x ndim linear system
    # A[i, j] * X = b[i, j]
    A = np.zeros(reference_image.shape + (ndim, ndim), dtype=dtype)
    b = np.zeros(reference_image.shape + (ndim,), dtype=dtype)

    grad = np.stack(np.gradient(moving_image), axis=0)
    error_image = reference_image - moving_image

    # Local linear systems creation
    for i, j in combinations_with_replacement(range(ndim), 2):
        A[..., i, j] = A[..., j, i] = filter_func(grad[i] * grad[j])

    for i in range(ndim):
        b[..., i] = filter_func(grad[i] * error_image)

    # Don't consider badly conditioned linear systems
    idx = abs(np.linalg.det(A)) < 1e-14
    A[idx] = np.eye(ndim, dtype=dtype)
    b[idx] = 0

    # Solve the local linear systems
    flow = np.moveaxis(np.linalg.solve(A, b), ndim, 0)
    return flow


def mean_flow(reference_image, moving_image, radius=3):
    """Average displacement along each image axis."""
    flow = local_flow(reference_image, moving_image, radius)
    return flow.reshape(flow.shape[0], -1).mean(axis=1)
