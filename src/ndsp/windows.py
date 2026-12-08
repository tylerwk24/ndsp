"""Causal integration on the common update clock. Never mix chronological splits."""

import numpy as np


def integrate(x, sizes, width, weights=None):
    """Sum event counts, or average frame means weighted by actual ADC sample counts.

    Short initial windows are retained to preserve indexing. The decoder excludes them.
    """
    if width == 1:
        return x
    if sum(sizes) != len(x):
        raise ValueError("Feature length differs from split sizes")
    result = np.empty(x.shape, dtype=np.float32)
    start = 0
    for size in sizes:
        end = start + size
        stop = np.arange(1, size + 1)
        first = np.maximum(0, stop - width)

        def trailing(values, size=size, stop=stop, first=first):
            prefix = np.zeros((size + 1, values.shape[1]), dtype=np.float64)
            np.cumsum(values, axis=0, dtype=np.float64, out=prefix[1:])
            return prefix[stop] - prefix[first]

        values = x[start:end]
        if weights is None:
            result[start:end] = trailing(values)
        else:
            mass = np.asarray(weights[start:end], dtype=np.float64)[:, None]
            result[start:end] = trailing(values * mass) / trailing(mass)
        start = end
    return result


def _split(x, sizes):
    return np.split(x, np.cumsum(sizes)[:-1])


def _average(x, ix):
    return (np.add.reduceat(x, ix[:-1], axis=0) / np.diff(ix)[:, None]).astype("f4")
