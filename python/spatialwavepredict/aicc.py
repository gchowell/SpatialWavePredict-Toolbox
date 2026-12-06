"""AICc, the number of estimated parameters and the error structure.

Ports of ``getAICc.m``, ``get_nparams.m`` and ``spatialWaveErrorStructure.m``.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import gammaln

from .errors import SpatialWaveError
from .likelihood import getSpatialWaveObjective
from .utils import Struct

_GROWTH_PARAMETERS = {0: 2, 1: 3, 2: 4, 3: 2, 4: 3, 5: 2}  # GGM, GLM, GRM, logistic, Richards, Gompertz


def get_nparams(method1, dist1, npatches, flag1, fixI0, onset_fixed):
    """Number of estimated parameters of a spatial wave model.

    Port of ``get_nparams.m``. The growth parameters are shared by all
    sub-epidemics, so they are counted once: GGM 2, GLM 3, GRM 4, logistic 2,
    Richards 3, Gompertz 2. A wave of more than one sub-epidemic adds the
    decline rate q and, when the onsets are not fixed, the threshold C_thr.
    Plus 1 when the initial value is estimated (``fixI0 = 0``), and the
    parameters of the error structure: 1 for the residual variance of least
    squares (method 0, whatever dist1 is), 1 for alpha (methods 3 and 4), 2 for alpha and d (method 5),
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

    # Least squares counts the residual variance whatever dist1 is: its AICc is a
    # Gaussian likelihood with an estimated variance; dist1 only selects the
    # bootstrap noise. dist1 is kept in the signature and not used.
    if method1 == 0:  # least squares: residual variance
        numparams += 1
    elif method1 == 3 or method1 == 4:  # Neg. Binomial requires one more parameter (alpha)
        numparams += 1
    elif method1 == 5:
        numparams += 2  # Neg. Binomial requires 2 more parameters (alpha,d)
    elif method1 == 6:  # Laplace distribution for SAD method -- one parameter for the scale parameter
        numparams += 1
    return numparams


def criterion_labels(method1):
    """Names of the statistic and relative support actually used to rank fitted curves."""
    if method1 == 2:
        return Struct(
            score="penalized_pearson_chi2",
            support="relative_score_support",
            fit_term="twice_adjusted_pearson_chi2",
            score_title="Penalized Pearson chi-squared",
            support_title="Relative score support",
            ratio_title="Inverse relative score support",
        )
    return Struct(
        score="AICc",
        support="RelativeLikelihood",
        fit_term="neg2_log_likelihood",
        score_title="AICc",
        support_title="Relative likelihood",
        ratio_title="Evidence ratio",
    )


def getAICc(method1, dist1, npatches, flag1, fixI0, fval, n, onset_fixed, fvalAdjust=None):
    """Corrected Akaike information criterion of a fitted model.

    Port of ``getAICc.m``. ``fval`` is the objective at the optimum (SSE for
    method 0, sum of absolute deviations for method 6, negative log-likelihood
    without its data-only term for the count likelihoods, the Pearson
    chi-squared statistic for method 2), ``n`` the
    number of points of the fitted series and ``fvalAdjust`` the amount that
    completes ``fval`` to the likelihood of the points that carry information
    (:func:`spatialWaveAICcAdjustment`; omitted or ``None``: 0).

    Returns ``(AICc, part1, part2, numparams, nEff)``. With
    ``S = fval + fvalAdjust``:

    * For likelihood methods, ``part1`` is -2 log L of the informative points:
      ``nEff*log(S/nEff) + nEff*log(2*pi) + nEff`` for least squares (complete
      Gaussian likelihood), ``2*nEff*log(2*S/nEff) + 2*nEff`` for absolute
      deviations (Laplace) and ``2*S`` otherwise;
    * ``part2 = 2k + 2k(k+1)/(nEff-k-1)`` with ``k = numparams``;
    * ``nEff = n - 1`` when ``fixI0 = 1`` (the toolbox always fits that way):
      the model starts at the first observation, so the first fitted value is
      that observation whatever the parameters are, and the point carries no
      information about them.

    Revision SW-12 (December 2026), as in GrowthPredict and QuantDiffForecast. Before:
    ``n*log(SSE)`` for least squares, ``2*fval`` without ``sum(log(y!))`` for
    the count likelihoods, and ``n`` points. Within one run the first two
    changes add the same constant to every candidate; the third changes AICc
    differences slightly, and a candidate needs one more data point.

    Method 2 (Pearson chi-squared) is not a likelihood: its value ranks
    candidates fitted with method 2 and is not comparable with the others.

    The small-sample term is defined only for ``nEff > numparams + 1``;
    otherwise ``AICc = inf`` so that a model with more parameters than the data
    support can never be ranked ahead of a valid one.
    """
    if fvalAdjust is None:
        fvalAdjust = 0.0
    numparams = get_nparams(method1, dist1, npatches, flag1, fixI0, onset_fixed)

    nEff = n - 1 if fixI0 == 1 else n

    if nEff - numparams - 1 <= 0:
        return math.inf, math.nan, math.inf, numparams, nEff

    part2 = 2 * numparams + (2 * numparams * (numparams + 1)) / (nEff - numparams - 1)

    S = fval + fvalAdjust
    if method1 in (0, 6) and S < 0:
        # Taking the first point out of a sum of squares or of absolute
        # deviations cannot leave less than zero, except by rounding.
        if S < -1e-9 * max(1.0, abs(fval)):
            raise SpatialWaveError(
                "SpatialWave:AICcAdjustment",
                "fvalAdjust = %g removes more than the objective holds (fval = %g)." % (fvalAdjust, fval),
            )
        S = 0.0

    with_log = lambda v: math.log(v) if v > 0 else (-math.inf if v == 0 else math.nan)  # noqa: E731
    if method1 == 0:
        part1 = nEff * with_log(S / nEff) + nEff * math.log(2 * math.pi) + nEff
    elif method1 == 6:
        part1 = 2 * nEff * with_log(2 * S / nEff) + 2 * nEff
    else:
        part1 = 2 * S
    return part1 + part2, part1, part2, numparams, nEff


def spatialWaveAICcAdjustment(method1, ydata, firstFitted, alpha=None, d=None):
    """Complete the fitting objective to the likelihood AICc needs.

    Port of ``spatialWaveAICcAdjustment.m``. Returns ``(fvalAdjust, info)``.
    ``fval + fvalAdjust`` is the objective of the points that carry information
    about the parameters, complete with its data-only term::

        fvalAdjust = sum(gammaln(floor(y)+1)) over points 2..n    [methods 1, 3, 4, 5]
                     - (term of the first point in fval)           [every method]

    ``ydata`` is the series the objective was fitted to and ``firstFitted``
    the first value of the fitted curve on that scale: the model starts at the
    first observation, so it is the same for every parameter vector. Its term
    is evaluated as the objective evaluates it (a fitted value of 0 is replaced
    by 0.001): ``(y1-f1)**2`` for least squares, ``abs(y1-f1)`` for absolute
    deviations, ``f1 - y1*log(f1)`` for Poisson, ``(y1-f1)**2/f1`` for Pearson chi-squared and the negative
    binomial term for methods 3, 4 and 5 (which need ``alpha`` and ``d``). For
    least squares and absolute deviations it is zero unless the series is a
    moving average, whose first value is not the first observation.

    The data term is written with ``floor(y)``, as in the optimizer: for counts
    it is ``log(y!)``.

    ``info`` is a Struct: ``logFactorialTerm``, ``firstPointTerm``,
    ``nInformative`` (``n - 1``).
    """
    if not (_is_number(method1) and method1 in (0, 1, 2, 3, 4, 5, 6)):
        raise SpatialWaveError("SpatialWave:AICcAdjustment", "method1 must be an integer from 0 to 6.")
    try:
        y = np.asarray(ydata, dtype=float).ravel()
    except (TypeError, ValueError):
        y = np.empty(0)
    if not (y.size > 0 and np.all(np.isfinite(y))):
        raise SpatialWaveError("SpatialWave:AICcAdjustment", "ydata must be a nonempty finite real vector.")
    if not (_is_number(firstFitted) and math.isfinite(float(firstFitted))):
        raise SpatialWaveError("SpatialWave:AICcAdjustment", "firstFitted must be one finite real number.")
    alpha = 0.0 if alpha is None else alpha
    d = 1.0 if d is None else d

    y1 = float(y[0])
    f1 = float(firstFitted)
    if f1 == 0:
        f1 = 0.001  # the objective's own replacement of a zero fitted value

    logFactorialTerm = 0.0
    if method1 in (1, 3, 4, 5):
        logFactorialTerm = float(np.sum(gammaln(np.maximum(np.floor(y[1:]), 0) + 1)))

    with np.errstate(all="ignore"):
        firstPointTerm = float(getSpatialWaveObjective([y1], [f1], method1, alpha, d)[0])
    if not math.isfinite(firstPointTerm):
        raise SpatialWaveError(
            "SpatialWave:AICcAdjustment",
            "The term of the first point is not a finite real number (method1 = %d, first value %g, "
            "first fitted value %g)." % (method1, y1, f1),
        )

    fvalAdjust = logFactorialTerm - firstPointTerm
    info = Struct(logFactorialTerm=logFactorialTerm, firstPointTerm=firstPointTerm, nInformative=int(y.size - 1))
    return fvalAdjust, info


def _is_number(v):
    if isinstance(v, (bool, np.bool_)):
        return False
    if isinstance(v, (int, float, np.integer, np.floating)):
        return True
    return isinstance(v, np.ndarray) and v.size == 1 and v.dtype.kind in "iuf"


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
