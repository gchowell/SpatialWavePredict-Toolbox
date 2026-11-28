"""AICc, the number of estimated parameters and the error structure.

Ports of ``getAICc.m``, ``get_nparams.m`` and ``spatialWaveErrorStructure.m``.
"""

from __future__ import annotations

import math

import numpy as np

from .errors import SpatialWaveError

_GROWTH_PARAMETERS = {0: 2, 1: 3, 2: 4, 3: 2, 4: 3, 5: 2}  # GGM, GLM, GRM, logistic, Richards, Gompertz


def get_nparams(method1, dist1, npatches, flag1, fixI0, onset_fixed):
    """Number of estimated parameters of a spatial wave model.

    Port of ``get_nparams.m``. The growth parameters are shared by all
    sub-epidemics, so they are counted once: GGM 2, GLM 3, GRM 4, logistic 2,
    Richards 3, Gompertz 2. A wave of more than one sub-epidemic adds the
    decline rate q and, when the onsets are not fixed, the threshold C_thr.
    Plus 1 when the initial value is estimated (``fixI0 = 0``), and the
    parameters of the error structure: 1 for the normal variance (method 0
    with dist 0), 1 for alpha (methods 3 and 4), 2 for alpha and d (method 5),
    1 for the Laplace scale (method 6).
    """
    if flag1 not in _GROWTH_PARAMETERS:
        raise SpatialWaveError("SpatialWave:InvalidModelFlag", "flag1 must be an integer from 0 to 5.")
    numparams = _GROWTH_PARAMETERS[int(flag1)]

    if npatches > 1:
        if onset_fixed == 0:
            numparams += 2  # q, Cthr
        elif onset_fixed == 1:
            numparams += 1  # q

    if fixI0 == 0:  # fix initial datum or estimated
        numparams += 1

    if method1 == 0 and dist1 == 0:  # Normal distribution -- one parameter for variance
        numparams += 1
    elif method1 == 3 or method1 == 4:  # Neg. Binomial requires one more parameter (alpha)
        numparams += 1
    elif method1 == 5:
        numparams += 2  # Neg. Binomial requires 2 more parameters (alpha,d)
    elif method1 == 6:  # Laplace distribution for SAD method -- one parameter for the scale parameter
        numparams += 1
    return numparams


def getAICc(method1, dist1, npatches, flag1, fixI0, fval, n, onset_fixed):
    """Corrected Akaike information criterion of a fitted model.

    Port of ``getAICc.m``. ``fval`` is the objective at the optimum (SSE for
    method 0, sum of absolute deviations for method 6, negative log-likelihood
    without its data constant otherwise) and ``n`` the number of data points.

    Returns ``(AICc, part1, part2, numparams)``; ``part1`` is the goodness of
    fit and ``part2`` the penalty. The small-sample term is defined only for
    ``n > numparams + 1``; otherwise ``AICc = inf`` so that a model with more
    parameters than the data support can never be ranked ahead of a valid one.
    """
    numparams = get_nparams(method1, dist1, npatches, flag1, fixI0, onset_fixed)

    if n - numparams - 1 <= 0:
        return math.inf, math.nan, math.inf, numparams

    correction = 2 * numparams + (2 * numparams * (numparams + 1)) / (n - numparams - 1)
    with_log = lambda v: math.log(v) if v > 0 else (-math.inf if v == 0 else math.nan)  # noqa: E731
    if method1 == 0:
        part1 = n * with_log(fval)
        part2 = correction
    elif method1 == 6:
        part1 = 2 * n * with_log(2 * fval / n)
        part2 = 2 * n + correction
    else:
        part1 = -2 * (-fval)
        part2 = correction
    return part1 + part2, part1, part2, numparams


def _is_scalar_number(v):
    if isinstance(v, (bool, np.bool_)):
        return False
    if isinstance(v, (int, float, np.integer, np.floating)):
        return True
    return isinstance(v, np.ndarray) and v.size == 1 and v.dtype.kind in "iuf"


def spatialWaveErrorStructure(method1, dist1):
    """The error structure that goes with an estimation method.

    Port of ``spatialWaveErrorStructure.m``. Returns ``dist1``:

    ========  =====================================================
    method1   dist1
    ========  =====================================================
    0 or 2    0 (normal), 1 (Poisson) or 2 (negative binomial with
              VAR = factor*mean), as given
    1         1
    3, 4, 5   the same number as the method
    6         6 (Laplace)
    ========  =====================================================

    A method/distribution pair that cannot run raises
    ``SpatialWave:InvalidSettings``.
    """
    if not (_is_scalar_number(method1) and method1 in (0, 1, 2, 3, 4, 5, 6)):
        raise SpatialWaveError("SpatialWave:InvalidSettings", "method1 must be 0, 1, 2, 3, 4, 5 or 6.")
    method1 = int(method1)
    if method1 in (0, 2):
        if not (_is_scalar_number(dist1) and dist1 in (0, 1, 2)):
            raise SpatialWaveError(
                "SpatialWave:InvalidSettings",
                "method1 = %d needs dist1 = 0 (normal), 1 (Poisson) or 2 (negative binomial with "
                "VAR = factor*mean). Set dist1 in options.m." % method1,
            )
        return int(dist1)
    if method1 == 1:
        return 1
    if method1 in (3, 4, 5):
        return method1
    return 6
