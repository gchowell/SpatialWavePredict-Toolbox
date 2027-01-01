"""Coordinates that enter a spatial wave equation and its likelihood."""

import numpy as np

from .errors import SpatialWaveError


# Simulator vectors stay finite and seven columns wide. Only missing
# coordinates are replaced. Reports use NaN instead of these placeholders.
_NEUTRAL = np.array([0., 1., 1., 1., 0., 0., 0.])


def parameter_mask(flag1, method1, npatches):
    """Return applicability in [r, p, a, K, q, alpha, d] order.

    For optimization pass the configured patch cap. For AICc pass the
    active count. A missing argument keeps the corresponding legacy
    coordinates available in reports that lack model metadata.
    """
    used = np.ones(7, dtype=bool)
    if flag1 is not None:
        if flag1 not in range(6):
            raise SpatialWaveError("SpatialWave:InvalidModelFlag", "flag1 must be an integer from 0 to 5.")
        used[1] = flag1 in (0, 1, 2)
        used[2] = flag1 in (2, 4)
        used[3:5] = flag1 != 0
    if npatches is not None and npatches <= 1:
        used[4] = False
    if method1 is not None:
        used[5:] = method1 in (3, 4, 5), method1 == 5
    return used
