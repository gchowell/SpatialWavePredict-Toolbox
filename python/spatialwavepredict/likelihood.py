"""Fitting objective and the negative-binomial likelihood.

Ports of ``spatialWaveNegativeBinomialNLL.m``, ``getSpatialWaveObjective.m``
and ``spatialWaveObjective.m``.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import gammaln

from .errors import SpatialWaveError
from .model import simulateSpatialWave
from .utils import Struct

_LOG16 = math.log(16.0)


def _is_real_scalar(v):
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_))


def spatialWaveNegativeBinomialNLL(y, mu, alpha, d, method):
    """Negative-binomial fitting objective of the toolbox.

    Port of ``spatialWaveNegativeBinomialNLL.m``.

    ``method`` 3: variance = mu + alpha*mu; 4: variance = mu + alpha*mu^2;
    5: variance = mu + alpha*mu^d.

    The value is the negative log-likelihood WITHOUT ``sum(gammaln(y+1))``, as
    in the original objective. For fractional ``y`` the legacy convention is
    kept: the product term uses ``floor(y)`` factors,
    ``gammaln(r + floor(y)) - gammaln(r)``, and the other terms ``y`` itself.
    At ``mu = 0`` a zero observation contributes zero and a positive count
    gives ``inf``. Method 5 requires positive d when alpha is positive.
    Invalid numeric values return ``inf``;
    shape and method errors raise. At ``alpha = 0`` integer ``y`` give the
    Poisson limit and fractional ``y`` give ``inf``.
    """
    try:
        y = np.asarray(y)
        mu = np.asarray(mu)
        shape_ok = (
            y.dtype.kind in "biufc"
            and mu.dtype.kind in "biufc"
            and y.size > 0
            and mu.size == y.size
            and (y.ndim <= 1 or (y.ndim == 2 and 1 in y.shape))
            and (mu.ndim <= 1 or (mu.ndim == 2 and 1 in mu.shape))
        )
    except (TypeError, ValueError):
        shape_ok = False
    if not shape_ok:
        raise SpatialWaveError(
            "SpatialWave:NBInputShape", "Y and MU must be nonempty numeric vectors of equal length."
        )
    if not (_is_real_scalar(method) and method in (3, 4, 5)):
        raise SpatialWaveError("SpatialWave:NBMethod", "NB method must be 3, 4, or 5.")

    nll = math.inf
    if (
        y.dtype.kind == "c"
        or mu.dtype.kind == "c"
        or not (_is_real_scalar(alpha) and math.isfinite(alpha) and alpha >= 0)
        or not (_is_real_scalar(d) and math.isfinite(d))
    ):
        return nll
    y = y.astype(float).ravel()
    mu = mu.astype(float).ravel()
    if np.any(~np.isfinite(y) | (y < 0) | ~np.isfinite(mu) | (mu < 0)) or (method == 5 and alpha > 0 and d <= 0):
        return nll
    # Drop zero contributions before logarithms and the alpha=0 Poisson limit.
    zero = mu == 0
    if np.any(zero):
        if np.any(y[zero] > 0):
            return nll
        if np.all(zero):
            return 0.0
        y, mu = y[~zero], mu[~zero]
    alpha = float(alpha)
    d = float(d)
    n = np.floor(y)
    logMu = np.log(mu)

    if alpha == 0:
        if np.all(y == n):
            nll = float(np.sum(mu - y * logMu))
            if not math.isfinite(nll):
                nll = math.inf
        return nll

    logAlpha = math.log(alpha)
    if method == 3:
        logBeta = np.full(mu.shape, logAlpha)
        logR = logMu - logAlpha
    elif method == 4:
        logBeta = logAlpha + logMu
        logR = np.full(mu.shape, -logAlpha)
    else:
        logBeta = logAlpha + (d - 1) * logMu
        logR = -logAlpha + (2 - d) * logMu
    if np.any(~np.isfinite(logBeta) | ~np.isfinite(logR)):
        return nll

    with np.errstate(all="ignore"):
        # beta = mu/r. Stable log(1+beta), log(beta/(1+beta)), and r*log(1+beta).
        logOnePlusBeta = np.maximum(logBeta, 0) + np.log1p(np.exp(-np.abs(logBeta)))
        logFailure = np.zeros(y.shape)
        penalty = np.zeros(y.shape)
        smallBeta = logBeta < 0
        if np.any(smallBeta):
            b = np.exp(logBeta[smallBeta])
            ratio = np.ones(b.shape)
            nonzero = b > 0
            ratio[nonzero] = np.log1p(b[nonzero]) / b[nonzero]
            logFailure[smallBeta] = logBeta[smallBeta] - np.log1p(b)
            penalty[smallBeta] = mu[smallBeta] * ratio
        big = ~smallBeta
        if np.any(big):
            logFailure[big] = -np.log1p(np.exp(-logBeta[big]))
            penalty[big] = np.exp(logR[big] + np.log(logOnePlusBeta[big]))

        logTerms = np.zeros(y.shape)
        largeR = logR >= _LOG16
        if np.any(~largeR):
            # Gamma recurrence removes gammaln(r)'s singularity as r approaches 0:
            # log Gamma(r+n)-log Gamma(r) = log(r)+log Gamma(r+n)-log Gamma(r+1).
            ii = np.flatnonzero(~largeR)
            ni = n[ii]
            r = np.exp(logR[ii])
            rising = np.zeros(ni.shape)
            positive = ni > 0
            rising[positive] = logR[ii[positive]] + gammaln(r[positive] + ni[positive]) - gammaln(1 + r[positive])
            logTerms[ii] = rising + y[ii] * logFailure[ii] - penalty[ii]
        if np.any(largeR):
            ii = np.flatnonzero(largeR)
            ni = n[ii]
            correction = _scaledLogRisingFactorial(ni, logR[ii])
            # Cancel n*log(r) against n*log(beta) analytically, not numerically.
            # The (y-n)*log(beta) term MUST remain for legacy fractional inputs.
            logTerms[ii] = (
                ni * logMu[ii] + (y[ii] - ni) * logBeta[ii] + correction - y[ii] * logOnePlusBeta[ii] - penalty[ii]
            )
    if np.all(np.isfinite(logTerms)):
        nll = float(-np.sum(logTerms))
        if not math.isfinite(nll):
            nll = math.inf
    return nll


def _scaledLogRisingFactorial(n, logR):
    """log Gamma(r+n) - log Gamma(r) - n*log(r), for r >= 16 and integer n >= 0.

    With t = n/r and H(t) = ((1+t)*log1p(t) - t)/t the Stirling main term is
    n*H(t) - 0.5*log1p(t), which avoids subtracting quantities of order
    r*log(r). Corrections through r^(-9).
    """
    correction = np.zeros(n.shape)
    active = n > 1  # n=0 and n=1 give exactly zero, including at r=Inf.
    if not np.any(active):
        return correction
    nn = n[active]
    u = np.exp(-logR[active])
    t = nn * u
    L = np.log1p(t)
    H = np.zeros(t.shape)
    small = t <= 0.01
    s = t[small]
    # Taylor polynomial through t^9; first omitted term <= t^10/110.
    H[small] = s * (
        1 / 2
        + s * (-1 / 6 + s * (1 / 12 + s * (-1 / 20 + s * (1 / 30 + s * (-1 / 42 + s * (1 / 56 + s * (-1 / 72 + s / 90)))))))
    )
    H[~small] = (1 + 1 / t[~small]) * L[~small] - 1
    # S(r+n)-S(r); expm1 retains accuracy when n/r is tiny.
    u2 = u * u
    stirlingDifference = u * (
        np.expm1(-L) / 12
        + u2 * (-np.expm1(-3 * L) / 360 + u2 * (np.expm1(-5 * L) / 1260 + u2 * (-np.expm1(-7 * L) / 1680 + u2 * np.expm1(-9 * L) / 1188)))
    )
    correction[active] = nn * H - 0.5 * L + stirlingDifference
    return correction


def getSpatialWaveObjective(ydata, yfit, method1, alpha=None, d=None, conditionNB=False):
    """Value of the fitting objective for a model curve.

    Port of ``getSpatialWaveObjective.m``. ``method1``: 0 sum of squared
    errors; 1 Poisson negative log-likelihood (without its data constant);
    2 Pearson chi-squared; 3, 4, 5 negative-binomial negative log-likelihood
    (:func:`spatialWaveNegativeBinomialNLL`); 6 sum of absolute deviations.

    Set ``conditionNB=True`` for the fitted NB trajectory, whose first count
    supplies the initial state. The default evaluates all supplied rows.

    Return the objective and the original means. A zero mean contributes
    zero for a zero count and gives infinity for a positive count.
    """
    if np.iscomplexobj(yfit) or np.iscomplexobj(ydata):
        return math.inf, np.asarray(yfit).ravel()
    ydata = np.asarray(ydata, dtype=float).ravel()
    yfit = np.array(yfit, dtype=float).ravel()
    if (ydata.size == 0 or ydata.size != yfit.size or not np.all(np.isfinite(ydata))
            or not np.all(np.isfinite(yfit)) or np.any(yfit < 0)):
        return math.inf, yfit
    with np.errstate(all="ignore"):
        if method1 == 0:
            objfunction = float(np.sum((ydata - yfit) ** 2))
        elif method1 in (1, 2):
            if np.any((ydata < 0) | ((ydata > 0) & (yfit == 0))):
                return math.inf, yfit
            positive = yfit > 0
            y, mu = ydata[positive], yfit[positive]
            if method1 == 1:
                objfunction = float(np.sum(mu - y * np.log(mu)))
            else:
                objfunction = float(np.sum((y - mu) ** 2 / mu))
        elif method1 in (3, 4, 5):
            start = 1 if conditionNB else 0
            objfunction = spatialWaveNegativeBinomialNLL(ydata[start:], yfit[start:], alpha, d, method1)
        elif method1 == 6:  # Sum of Absolute Deviations (SAD)
            objfunction = float(np.sum(np.abs(ydata - yfit)))
        else:
            raise SpatialWaveError("SpatialWave:InvalidMethod", "method1 must be 0, 1, 2, 3, 4, 5 or 6.")
    return objfunction, yfit


def spatialWaveObjective(z, context):
    """Fitting objective with an explicit context.

    Port of ``spatialWaveObjective.m``.

    Parameters
    ----------
    z : parameter vector ``[r, p, a, K, q, alpha, d]``
    context : dict / Struct with the fields ``timevect``, ``ydata``, ``I0``,
        ``npatches``, ``onset_fixed``, ``onset_thr``, ``flag1``,
        ``typedecline1``, ``method1`` and ``odeOptions``; optionally
        ``weekdayFactor``, one day-of-week factor per time point that the
        model curve is multiplied by (:func:`spatialWaveWeekdayCurve`).

    Returns
    -------
    ``(value, detail)``
        ``value`` is the objective (:func:`getSpatialWaveObjective`).
        ``detail`` is a Struct: ``success``, ``message``, ``nActive``
        (sub-epidemics active by the end of the grid), ``activation``,
        ``curve`` (fitted incidence), ``componentCurves`` (cumulative by component).

    A parameter vector is invalid (``detail.success`` False, ``value`` 1e10)
    when simulation fails, an all-zero curve contradicts a positive initial count, or the
    objective is not a finite real number.
    """
    value = 1e10
    detail = Struct(success=False, message="", nActive=0, activation=None, curve=None, componentCurves=None)
    try:
        try:
            zz = np.asarray(z, dtype=float).ravel()
        except (TypeError, ValueError):
            zz = np.empty(0)
        if not (zz.size == 7 and np.all(np.isfinite(zz))):
            detail.message = "Parameter vector must hold 7 finite real values [r p a K q alpha d]."
            return value, detail
        _, components, yfit, _, activation = simulateSpatialWave(
            context["timevect"], context["I0"], context["npatches"], context["onset_fixed"], context["onset_thr"],
            context["flag1"], context["typedecline1"], float(zz[0]), float(zz[1]), float(zz[2]), float(zz[3]),
            float(zz[4]), context["odeOptions"],
        )  # fmt: skip
        detail.componentCurves = components
        detail.activation = activation
        detail.nActive = activation.nActive
        weekdayFactor = context.get("weekdayFactor")
        if weekdayFactor is not None and np.size(weekdayFactor) > 0:
            yfit = yfit * np.asarray(weekdayFactor, dtype=float).ravel()
        if np.asarray(context["ydata"]).ravel()[0] > 0 and np.all(yfit == 0):
            detail.message = "The fitted curve is identically zero."
            return value, detail
        v, curve = getSpatialWaveObjective(context["ydata"], yfit, context["method1"], float(zz[5]), float(zz[6]), conditionNB=True)
        if not math.isfinite(v):
            detail.message = "The objective is not a finite real number at this parameter vector."
            return value, detail
        value = v
        detail.success = True
        detail.curve = curve
    except SpatialWaveError as ME:
        value = 1e10
        detail.success = False
        detail.message = "%s: %s" % (ME.identifier, ME.message)
    except Exception as ME:  # any other failure also marks the vector as invalid
        value = 1e10
        detail.success = False
        detail.message = "%s: %s" % (type(ME).__name__, ME)
    return value, detail
