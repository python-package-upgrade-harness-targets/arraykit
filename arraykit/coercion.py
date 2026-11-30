import warnings

import numpy as np


def coerce_float64(arr, nan_policy='raise', handle_inf=True,
                   ravel=True, ravel_order='C'):
    """Flatten real or complex array-likes to float64 (complex values become re, im pairs) and handle NaNs."""
    if np.iscomplexobj(arr):
        arr = np.asfarray(arr, dtype=np.complex128).view(np.float64)
    else:
        arr = np.asfarray(arr, dtype=np.float64)

    if ravel:
        arr = arr.ravel(order=ravel_order)

    if nan_policy not in ('propagate', 'omit', 'raise'):
        raise ValueError("nan_policy must be 'propagate', 'omit', or 'raise'.")

    if handle_inf:
        handler_func = lambda x: ~np.isfinite(x)
    else:
        handler_func = np.isnan

    if nan_policy == 'omit':
        # mask locates any values to remove
        mask = ~handler_func(arr)
        if not np.all(mask):  # there are some NaNs/infs/missing values
            return arr[mask]

    if nan_policy == 'raise':
        try:
            # Calling np.sum to avoid creating a huge array into memory
            # e.g. np.isnan(a).any()
            with np.errstate(invalid='ignore'):
                contains_nan = handler_func(np.sum(arr))
        except TypeError:
            # If the check cannot be properly performed we fallback to omitting
            # nan values and raising a warning. This can happen when attempting to
            # sum things that are not numbers (e.g. as in the function `mode`).
            contains_nan = False
            warnings.warn("The input array could not be checked for NaNs. "
                          "NaNs will be ignored.", RuntimeWarning)

        if contains_nan:
            msg = 'NaN values detected in your input data'
            raise ValueError(msg)
    return arr
