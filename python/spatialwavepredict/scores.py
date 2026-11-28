"""Forecast scores, quantiles, ensemble weights and the flat baseline.

Ports of ``computeQuantiles.m``, ``computeWIS.m``,
``computeforecastperformance.m``, ``spatialWaveWeightedQuantile.m``,
``spatialWaveBaselineForecast.m``, ``spatialWaveEnsembleWeights.m``,
``getSpatialWaveAICcWeights.m``, ``spatialWaveQuantileScores.m``,
``spatialWaveForecastScores.m`` and ``spatialWaveModelErrorIntervals.m``.
"""

from __future__ import annotations

import math

import numpy as np

from .errors import SpatialWaveError, spatialWaveWarning
from .io import ALPHAQUANTILES
from .utils import Struct, mat2str, quantile

# central prediction intervals of the weighted interval score (COVID-19 Forecast Hub)
WIS_ALPHAS = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def _is_real_scalar(v):
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_))


def _clip0(q):
    """``(q >= 0) .* q``: negative values become 0, NaN stays NaN."""
    q = np.asarray(q, dtype=float)
    with np.errstate(invalid="ignore"):
        return (q >= 0) * q + 0.0  # + 0.0 turns -0.0 into 0.0


# <============================================================================>
# <============================ Weighted quantiles ============================>
# <============================================================================>


def spatialWaveWeightedQuantile(X, p, w=None):
    """Quantiles of weighted curves at each time point.

    Port of ``spatialWaveWeightedQuantile.m``.

    ``X``  T-by-N, one row per time point and one column per curve
    ``p``  probabilities, each from 0 to 1
    ``w``  N nonnegative weights, one per curve; they need not sum to 1.
           None = every curve weighs the same.

    Returns ``q``, T-by-len(p); ``q[i, k]`` is the ``p[k]`` quantile of row
    ``i`` of ``X``.

    Definition. At one time point, sort the values and carry their weights
    along, scaled to sum to 1. The value ``x(j)`` is the quantile of
    probability ``P(j) = w(1) + ... + w(j-1) + w(j)/2``; quantiles between two
    values are linearly interpolated, and probabilities below ``P(1)`` or
    above ``P(n)`` give ``x(1)`` or ``x(n)``. With equal weights this is the
    definition of MATLAB's ``quantile``. Equal values share their weights
    equally, so the result does not depend on the order of the curves. Curves
    with weight 0 and NaN values are left out; a row with no value left gives
    NaN.
    """
    try:
        X = np.asarray(X, dtype=float)
    except (TypeError, ValueError):
        X = None
    if X is not None and X.ndim == 1:
        X = X.reshape(1, -1)
    if X is None or X.ndim != 2:
        raise SpatialWaveError(
            "SpatialWave:WeightedQuantile",
            "X must be a real matrix, one row per time point and one column per curve.",
        )
    try:
        p = np.asarray(p, dtype=float).ravel()
        ok = p.size > 0 and bool(np.all((p >= 0) & (p <= 1)))
    except (TypeError, ValueError):
        ok = False
    if not ok:
        raise SpatialWaveError("SpatialWave:WeightedQuantile", "The probabilities must be numbers from 0 to 1.")
    T, N = X.shape
    if w is None or np.size(w) == 0:
        w = np.ones(N)
    try:
        w = np.asarray(w, dtype=float).ravel()
        ok = w.size == N and bool(np.all(np.isfinite(w)) and np.all(w >= 0))
    except (TypeError, ValueError):
        ok = False
    if not ok:
        raise SpatialWaveError(
            "SpatialWave:WeightedQuantile",
            "Give one finite, nonnegative weight per curve (%d curves, %d weights)." % (N, np.size(w)),
        )
    q = np.full((T, p.size), np.nan)
    used = w > 0
    for i in range(T):
        x = X[i, :]
        ok = used & ~np.isnan(x)
        if not np.any(ok):
            continue
        order = np.argsort(x[ok], kind="stable")
        xs = x[ok][order]
        ws = w[ok][order]
        ws = ws / ws.sum()
        n = xs.size
        # equal values share their weights equally
        group = np.concatenate(([0], np.cumsum(np.diff(xs) != 0)))
        if group[-1] < n - 1:
            groupWeight = np.bincount(group, weights=ws)
            groupSize = np.bincount(group)
            ws = groupWeight[group] / groupSize[group]
        # probability of each sorted value: the weight below it plus half its own
        P = np.cumsum(ws) - ws / 2
        j = np.searchsorted(P, p, side="right")  # number of values at or below p
        out = np.empty(p.size)
        low = j == 0
        high = j == n
        mid = ~(low | high)
        out[low] = xs[0]
        out[high] = xs[n - 1]
        if np.any(mid):
            jm = j[mid]
            # P(j) <= p < P(j+1), so the denominator is positive
            out[mid] = xs[jm - 1] + (p[mid] - P[jm - 1]) / (P[jm] - P[jm - 1]) * (xs[jm] - xs[jm - 1])
        q[i, :] = out
    return q


def _rowQuantile(curves, p, weights=None):
    """Quantiles ``p`` of the curves (columns) at each time point (row): rows-by-len(p)."""
    curves = np.asarray(curves, dtype=float)
    if curves.ndim == 1:
        curves = curves.reshape(1, -1)
    p = np.atleast_1d(np.asarray(p, dtype=float))
    if weights is None or np.size(weights) == 0:
        if curves.shape[0] == 0:
            return np.zeros((0, p.size))
        return np.asarray(quantile(curves, p, axis=1)).T
    return spatialWaveWeightedQuantile(curves, p, weights)


def _rowMedian(curves, weights=None):
    return _rowQuantile(curves, [0.5], weights)[:, 0]


# <============================================================================>
# <================================ Quantiles =================================>
# <============================================================================>


def computeQuantiles(data1, curvesforecasts2, forecastingperiod, weights2=None):
    """The 23 predictive quantiles of the calibration and the forecast period.

    Port of ``computeQuantiles.m``. ``data1`` has one row per calibration time
    point; ``curvesforecasts2`` one row per time point (calibration followed
    by forecast) and one column per curve; ``weights2`` (optional) one weight
    per curve.

    Returns ``(quantilesc1, quantilesf1, alphaquantiles)``; negative quantiles
    are set to 0.
    """
    curves = np.asarray(curvesforecasts2, dtype=float)
    tf2 = np.asarray(data1).shape[0]
    forecastingperiod = int(forecastingperiod)
    quantilesc1 = _clip0(_rowQuantile(curves[:tf2, :], ALPHAQUANTILES, weights2))
    quantilesf1 = np.zeros((forecastingperiod, len(ALPHAQUANTILES)))
    if forecastingperiod > 0:
        quantilesf1 = _clip0(_rowQuantile(curves[tf2 : tf2 + forecastingperiod, :], ALPHAQUANTILES, weights2))
    return quantilesc1, quantilesf1, np.array(ALPHAQUANTILES)


# <============================================================================>
# <========================= Weighted interval score ==========================>
# <============================================================================>


def _wis_rows(y, curves, weights):
    """WIS of each observation ``y[i]`` against row ``i`` of ``curves``."""
    alphas = np.array(WIS_ALPHAS)
    K = alphas.size
    w0 = 1 / 2
    probs = np.concatenate([alphas / 2, 1 - alphas / 2, [0.5]])
    Q = _rowQuantile(curves, probs, weights)
    Lt = _clip0(Q[:, :K])
    Ut = _clip0(Q[:, K : 2 * K])
    m = Q[:, 2 * K]
    y = np.asarray(y, dtype=float).reshape(-1, 1)
    IS = (Ut - Lt) + (2 / alphas) * (Lt - y) * (y < Lt) + (2 / alphas) * (y - Ut) * (y > Ut)
    sum1 = np.sum((alphas / 2) * IS, axis=1)
    return (1 / (K + 1 / 2)) * (w0 * np.abs(y[:, 0] - m) + sum1)


def computeWIS(data1, datalatest, curvesforecasts2, forecastingperiod, weights2=None):
    """Weighted interval score of the calibration period and of every horizon.

    Port of ``computeWIS.m``. The score uses the median and the 11 central
    intervals of the COVID-19 Forecast Hub (alpha = 0.02, 0.05, 0.1, ..., 0.9).

    ``data1``             calibration data (rows = time points)
    ``datalatest``        ``[time, observation]`` for the calibration period
                          followed by the forecast period
    ``curvesforecasts2``  predictive curves, rows = time points, columns = curves
    ``forecastingperiod`` number of forecast time points to score (0: none)
    ``weights2``          optional weight per curve (ensembles)

    Returns ``(WISC, WISFS, quantilesc1, quantilesf1)``: ``WISC`` the mean WIS
    of the calibration period; ``WISFS`` one row ``[h, mean WIS over the first
    h forecast time points]`` per horizon; the 23 quantiles of both periods.
    """
    curves = np.asarray(curvesforecasts2, dtype=float)
    datalatest = np.asarray(datalatest, dtype=float)
    tf2 = np.asarray(data1).shape[0]
    forecastingperiod = int(forecastingperiod)

    # calibration period
    datac = datalatest[:tf2, 1]
    WISC = float(np.mean(_wis_rows(datac, curves[:tf2, :], weights2)))
    quantilesc1 = _clip0(_rowQuantile(curves[:tf2, :], ALPHAQUANTILES, weights2))

    # forecasting period
    WISFS = np.zeros((0, 2))
    quantilesf1 = np.zeros((forecastingperiod, len(ALPHAQUANTILES)))
    if forecastingperiod > 0:
        rows = slice(tf2, tf2 + forecastingperiod)
        dataf = datalatest[rows, 1]
        WISF = _wis_rows(dataf, curves[rows, :], weights2)
        horizons = np.arange(1, forecastingperiod + 1)
        WISFS = np.column_stack([horizons, np.cumsum(WISF) / horizons])
        quantilesf1 = _clip0(_rowQuantile(curves[rows, :], ALPHAQUANTILES, weights2))
    return WISC, WISFS, quantilesc1, quantilesf1


# <============================================================================>
# <============================ Performance metrics ===========================>
# <============================================================================>


def computeforecastperformance(
    data1, datalatest, curvesforecasts1, curvesforecasts2, forecastingperiod, weights1=None, weights2=None
):
    """Error, coverage and interval score of the calibration and forecast periods.

    Port of ``computeforecastperformance.m``.

    ``curvesforecasts1``  model trajectories (their median is the point forecast)
    ``curvesforecasts2``  predictive curves (trajectory plus noise), for the
                          95% prediction interval
    ``weights1``, ``weights2``  optional weight per column (ensembles)

    Returns ``(RMSECS, MSECS, MAECS, PICS, MISCS, RMSEFS, MSEFS, MAEFS, PIFS,
    MISFS)``. The first five are the numbers of the calibration period (root
    mean squared error, mean squared error, mean absolute error, coverage of
    the 95% prediction interval in percent, mean interval score). The last
    five have one row ``[h, value over the first h forecast time points]`` per
    horizon (empty when ``forecastingperiod`` is 0).
    """
    curves1 = np.asarray(curvesforecasts1, dtype=float)
    curves2 = np.asarray(curvesforecasts2, dtype=float)
    if curves1.ndim == 1:
        curves1 = curves1.reshape(-1, 1)
    if curves2.ndim == 1:
        curves2 = curves2.reshape(-1, 1)
    datalatest = np.asarray(datalatest, dtype=float)
    tf2 = np.asarray(data1).shape[0]
    forecastingperiod = int(forecastingperiod)

    def scores(y, c1, c2):
        ymean = _rowMedian(c1, weights1)
        Q = _rowQuantile(c2, [0.025, 0.975], weights2)
        Lt = _clip0(Q[:, 0])
        Ut = _clip0(Q[:, 1])
        err = y - ymean
        inside = (y >= Lt) & (y <= Ut)
        IS = (Ut - Lt) + (2 / 0.05) * (Lt - y) * (y < Lt) + (2 / 0.05) * (y - Ut) * (y > Ut)
        return err, inside, IS

    # calibration period
    datac = datalatest[:tf2, 1]
    err, inside, IS = scores(datac, curves1[:tf2, :], curves2[:tf2, :])
    MSEc = float(np.mean(err**2))
    RMSEc = math.sqrt(MSEc)
    MAEc = float(np.mean(np.abs(err)))
    PIc = 100 * float(np.sum(inside)) / datac.size
    MISc = float(np.mean(IS))

    # forecasting period
    empty = np.zeros((0, 2))
    RMSEFS, MSEFS, MAEFS, PIFS, MISFS = empty, empty, empty, empty, empty
    if forecastingperiod > 0:
        rows = slice(tf2, tf2 + forecastingperiod)
        dataf = datalatest[rows, 1]
        err, inside, IS = scores(dataf, curves1[rows, :], curves2[rows, :])
        h = np.arange(1, forecastingperiod + 1)
        mse = np.cumsum(err**2) / h
        MSEFS = np.column_stack([h, mse])
        RMSEFS = np.column_stack([h, np.sqrt(mse)])
        MAEFS = np.column_stack([h, np.cumsum(np.abs(err)) / h])
        PIFS = np.column_stack([h, 100 * np.cumsum(inside) / h])
        MISFS = np.column_stack([h, np.cumsum(IS) / h])
    return RMSEc, MSEc, MAEc, PIc, MISc, RMSEFS, MSEFS, MAEFS, PIFS, MISFS


# <============================================================================>
# <=============================== Flat baseline ==============================>
# <============================================================================>


def _sortedQuantile(x, p):
    """Quantiles of the sorted vector x by the rule of MATLAB's quantile."""
    n = x.size
    position = np.minimum(np.maximum(p * n + 0.5, 1), n)
    lower = np.floor(position).astype(int)
    upper = np.minimum(lower + 1, n)
    weight = position - lower
    return x[lower - 1] * (1 - weight) + x[upper - 1] * weight


def spatialWaveBaselineForecast(y, horizon, window, nSamples=None):
    """Flat baseline forecast with empirical uncertainty.

    Port of ``spatialWaveBaselineForecast.m``. The reference a model forecast
    should beat.

    Point forecast: the mean of the last ``window`` observations, for every
    horizon. Uncertainty: for horizon h the same rule is applied at every
    earlier time t of the series and its error
    ``e = y(t+h) - mean(y(t-window+1 : t))`` recorded; the forecast
    distribution at horizon h is the point forecast plus these errors and
    their negatives (both signs keep the median at the point forecast).
    Values below 0 are set to 0. If fewer than 5 errors exist for a horizon,
    the errors of the longest shorter horizon that has 5 are used; if none
    has, the uncertainty is not defined (NaN).

    Returns a Struct: ``level`` (the point forecast), ``point`` (one value per
    horizon), ``samples`` (horizon-by-nSamples, default 200: evenly spaced
    quantiles of the forecast distribution of each horizon; no random
    numbers), ``nErrors``, ``borrowed`` and ``window``.
    """
    if nSamples is None:
        nSamples = 200
    try:
        y = np.asarray(y, dtype=float)
        ok = y.size > 0 and (y.ndim <= 1 or (y.ndim == 2 and 1 in y.shape)) and bool(np.all(np.isfinite(y)))
    except (TypeError, ValueError):
        ok = False
    if not ok:
        raise SpatialWaveError("SpatialWave:Baseline", "The series must be a non-empty vector of finite numbers.")
    if not (_is_real_scalar(horizon) and math.isfinite(horizon) and horizon >= 1 and horizon == int(horizon)):
        raise SpatialWaveError("SpatialWave:Baseline", "The horizon must be a positive integer.")
    if not (_is_real_scalar(window) and math.isfinite(window) and window >= 1 and window == int(window)):
        raise SpatialWaveError("SpatialWave:Baseline", "The window must be a positive integer.")
    y = y.ravel()
    n = y.size
    horizon = int(horizon)
    nSamples = int(nSamples)
    window = min(int(window), n)
    B = Struct(
        level=float(np.mean(y[n - window :])), point=None, samples=np.full((horizon, nSamples), np.nan),
        nErrors=np.zeros(horizon, dtype=int), borrowed=np.zeros(horizon, dtype=bool), window=window,
    )  # fmt: skip
    B.point = np.full(horizon, B.level)

    # rolling mean of the last `window` values, available from t = window on
    c = np.concatenate(([0.0], np.cumsum(y)))
    level = (c[window : n + 1] - c[0 : n - window + 1]) / window  # level[k] is the mean ending at t = window+k (1-based)
    minErrors = 5
    probabilities = (np.arange(1, nSamples + 1) - 0.5) / nSamples
    lastGood = None
    for h in range(1, horizon + 1):
        nOrigins = n - h - window + 1  # origins t = window, ..., n-h
        if nOrigins >= 1:
            e = y[window + h - 1 : n] - level[:nOrigins]
        else:
            e = np.zeros(0)
        B.nErrors[h - 1] = e.size
        if e.size >= minErrors:
            lastGood = e
        elif lastGood is not None:
            e = lastGood
            B.borrowed[h - 1] = True
            B.nErrors[h - 1] = e.size
        else:
            continue  # uncertainty not defined at this horizon
        both = np.sort(np.concatenate([e, -e]))
        B.samples[h - 1, :] = np.maximum(B.level + _sortedQuantile(both, probabilities), 0)
    return B


# <============================================================================>
# <============================== Ensemble weights ============================>
# <============================================================================>


def _inverseScore(score, k, name, code):
    try:
        score = np.asarray(score, dtype=float).ravel()
        ok = score.size == k
    except (TypeError, ValueError):
        ok = False
    if not ok:
        raise SpatialWaveError(
            "SpatialWave:EnsembleWeights",
            "weight_type1 = %d needs one %s value per member model (%d)." % (code, name, k),
        )
    if not (np.all(np.isfinite(score)) and np.all(score > 0)):
        raise SpatialWaveError(
            "SpatialWave:EnsembleWeights",
            "weight_type1 = %d needs finite, positive %s values; received %s. They are zero when getperformance = 0."
            % (code, name, mat2str(score, 6)),
        )
    return (1 / score) / np.sum(1 / score)


def getSpatialWaveAICcWeights(RMSES, topmodels1, weight_type1):
    """AICc-based ensemble weights of selected ranked models.

    Port of ``getSpatialWaveAICcWeights.m``. ``RMSES`` has the layout
    ``[npatches, onset_thr, typedecline1, AICc]``; ``topmodels1`` holds
    distinct ONE-BASED ranks (rows of ``RMSES``). The result is in the order
    of ``topmodels1``.

    ``weight_type1 = 0``: normalized inverse-AICc weights (all selected AICc
    values must be strictly positive). ``weight_type1 = 1``: normalized
    Akaike relative-likelihood weights, ``exp(-(AICc - min(AICc))/2)``.

    Invalid selections are rejected, not silently dropped or reordered.
    """
    try:
        R = np.asarray(RMSES, dtype=float)
        ok = R.ndim == 2 and R.size > 0 and R.shape[1] == 4
    except (TypeError, ValueError):
        ok = False
    if not ok:
        raise SpatialWaveError(
            "SpatialWave:InvalidRankingMatrix",
            "RMSES must be a nonempty real numeric matrix with four columns: [npatches onset_thr typedecline1 AICc].",
        )
    try:
        selected = np.asarray(topmodels1, dtype=float)
        ok = selected.size > 0 and (selected.ndim <= 1 or (selected.ndim == 2 and 1 in selected.shape))
    except (TypeError, ValueError):
        ok = False
    if not ok:
        raise SpatialWaveError(
            "SpatialWave:InvalidModelSelection", "topmodels1 must be a nonempty vector of distinct valid model ranks."
        )
    selected = selected.ravel()
    if (
        np.any(~np.isfinite(selected))
        or np.any((selected < 1) | (selected > R.shape[0]))
        or np.any(selected != np.trunc(selected))
        or np.unique(selected).size != selected.size
    ):
        raise SpatialWaveError(
            "SpatialWave:InvalidModelSelection",
            "topmodels1 must contain distinct integer ranks between 1 and size(RMSES,1).",
        )
    if not (_is_real_scalar(weight_type1) and weight_type1 in (0, 1)):
        raise SpatialWaveError(
            "SpatialWave:InvalidAICcWeightType", "weight_type1 must be 0 (inverse AICc) or 1 (Akaike weights)."
        )
    # The fourth column is AICc; the third column is only a decline-family label.
    aicc = R[selected.astype(int) - 1, 3]
    if np.any(~np.isfinite(aicc)):
        raise SpatialWaveError(
            "SpatialWave:NonfiniteAICc", "Every selected model must have a finite AICc value in RMSES(:,4)."
        )
    if weight_type1 == 0:
        if np.any(aicc <= 0):
            raise SpatialWaveError(
                "SpatialWave:NonpositiveInverseAICc",
                "Inverse-AICc weighting requires strictly positive AICc. "
                "Use weight_type1=1 for valid finite zero or negative AICc.",
            )
        relativeWeights = np.min(aicc) / aicc
    else:
        # Normalize relative to the best SELECTED model.
        relativeWeights = np.exp(-0.5 * (aicc - np.min(aicc)))
    return relativeWeights / np.sum(relativeWeights)


def spatialWaveEnsembleWeights(weight_type1, RMSES, topmodels1, WISC=None, WISF=None):
    """Weights of the member models of an ensemble.

    Port of ``spatialWaveEnsembleWeights.m``. ``RMSES`` is the final ranking
    (``[npatches, onset_thr, typedecline1, AICc]``), ``topmodels1`` the
    ONE-BASED ranks of the members; ``WISC`` and ``WISF`` hold one weighted
    interval score per member (calibration; earlier forecasts), read only
    for codes 2 and 3. The result holds nonnegative weights that sum to 1,
    in the order of ``topmodels1``.

    ``weight_type1``: -1 equal weights; 1 Akaike weights
    (:func:`getSpatialWaveAICcWeights`); 0 the same with a warning (it used
    to be ``1/AICc``, which is not a weight); 2 proportional to ``1/WISC``;
    3 proportional to ``1/WISF``.
    """
    if not (_is_real_scalar(weight_type1) and weight_type1 in (-1, 0, 1, 2, 3)):
        raise SpatialWaveError(
            "SpatialWave:EnsembleWeights", "weight_type1 must be -1, 0, 1, 2 or 3 (see options_forecast.m)."
        )
    try:
        selected = np.asarray(topmodels1, dtype=float)
        ok = selected.size > 0 and (selected.ndim <= 1 or (selected.ndim == 2 and 1 in selected.shape))
    except (TypeError, ValueError):
        ok = False
    if not ok:
        raise SpatialWaveError(
            "SpatialWave:InvalidModelSelection", "topmodels1 must be a nonempty vector of distinct valid model ranks."
        )
    k = selected.size
    if weight_type1 == -1:
        weights = np.ones(k) / k
    elif weight_type1 in (0, 1):
        if weight_type1 == 0:
            spatialWaveWarning(
                "SpatialWave:WeightCodeZero",
                "weight_type1 = 0 used 1/AICc, which is not a weight (it depends on the additive "
                "constant of AICc and fails when AICc is zero or negative). It now gives Akaike "
                "weights, as weight_type1 = 1 does.",
            )
        weights = getSpatialWaveAICcWeights(RMSES, selected, 1)
    elif weight_type1 == 2:
        weights = _inverseScore(WISC, k, "WISC", 2)
    else:
        weights = _inverseScore(WISF, k, "WISF", 3)
    weights = np.asarray(weights, dtype=float).ravel()
    if not (np.all(np.isfinite(weights)) and np.all(weights >= 0) and abs(np.sum(weights) - 1) < 1e-12):
        raise SpatialWaveError(
            "SpatialWave:EnsembleWeights",
            "The ensemble weights are not finite, nonnegative numbers that sum to 1.",
        )
    return weights


# <============================================================================>
# <============= Scores from quantiles; intervals for model error =============>
# <============================================================================>


def spatialWaveQuantileScores(quantiles, observed):
    """WIS and 95% coverage of quantile forecasts, step by step.

    Port of ``spatialWaveQuantileScores.m``.

    ``quantiles``  H-by-23 forecast quantiles, one row per forecast step, at
        the levels 0.01, 0.025, 0.05, 0.10, ..., 0.95, 0.975, 0.99
    ``observed``   H observations

    Returns ``(wisStep, insideStep, levels)``: the weighted interval score of
    each step (11 central intervals and the median, as :func:`computeWIS`),
    1 where the observation lies in the 95% interval and 0 where it does not,
    and the 23 levels. A step with a quantile that is not finite gets NaN.

    The scores :func:`computeWIS` and :func:`computeforecastperformance`
    report for a horizon h are averages over the first h steps:
    ``mean(wisStep[:h])`` and ``100*mean(insideStep[:h])``.
    """
    levels = np.array(ALPHAQUANTILES)
    quantiles = np.asarray(quantiles, dtype=float)
    if quantiles.ndim == 1:
        quantiles = quantiles.reshape(1, -1)
    if quantiles.shape[1] != levels.size:
        raise SpatialWaveError(
            "SpatialWave:QuantileScores", "quantiles must have 23 columns, one per level (see the header)."
        )
    observed = np.asarray(observed, dtype=float).ravel()
    H = quantiles.shape[0]
    if observed.size != H:
        raise SpatialWaveError(
            "SpatialWave:QuantileScores", "One observation is needed for every row of quantiles."
        )
    alphas = WIS_ALPHAS
    K = len(alphas)
    wisStep = np.full(H, np.nan)
    insideStep = np.full(H, np.nan)
    for i in range(H):
        q = quantiles[i, :]
        y = observed[i]
        if not (np.all(np.isfinite(q)) and math.isfinite(y)):
            continue
        total = 0.5 * abs(y - q[11])
        for k in range(K):
            lower = q[k]  # level alpha/2
            upper = q[22 - k]  # level 1-alpha/2
            score = (upper - lower) + (2 / alphas[k]) * (lower - y) * (y < lower) + (2 / alphas[k]) * (y - upper) * (y > upper)
            total = total + (alphas[k] / 2) * score
        wisStep[i] = total / (K + 0.5)
        insideStep[i] = float(q[1] <= y <= q[21])
    return wisStep, insideStep, levels


def spatialWaveForecastScores(forecasts, original):
    """Scores over the first h steps from quantile forecasts.

    Port of ``spatialWaveForecastScores.m``.

    ``forecasts``  rows ``[date number, model, step h, observation, 23 quantiles]``
        (``R.forecasts`` of :func:`spatialWaveRollingForecast`, or the first
        output of :func:`spatialWaveModelErrorIntervals`)
    ``original``   the scores of the same forecasts as the forecast function
        gave them (``R.scores``): rows ``[date number, model, h, MAE, MSE,
        coverage, WIS, WIS of the baseline]``

    Returns scores in the layout of ``original``. MAE and MSE are copied (they
    belong to the point forecast); coverage and WIS are computed from the
    quantiles and averaged over the first h steps; the last column is the WIS
    of the baseline (model 0) of the same date and horizon.
    """
    forecasts = np.asarray(forecasts, dtype=float).reshape(-1, 27)
    scores = np.array(original, dtype=float, copy=True).reshape(-1, 8)
    scores[:, 5:8] = np.nan
    if forecasts.shape[0]:
        keys = np.unique(forecasts[:, 0:2], axis=0)
    else:
        keys = np.zeros((0, 2))
    for key in keys:
        rows = np.flatnonzero((forecasts[:, 0] == key[0]) & (forecasts[:, 1] == key[1]))
        rows = rows[np.argsort(forecasts[rows, 2], kind="stable")]
        steps = forecasts[rows, 2]
        if not np.array_equal(steps, np.arange(1, steps.size + 1)):
            raise SpatialWaveError(
                "SpatialWave:ForecastScores",
                "The steps of date %g, model %g are not 1, 2, ..., H." % (key[0], key[1]),
            )
        wisStep, insideStep, _ = spatialWaveQuantileScores(forecasts[rows, 4:27], forecasts[rows, 3])
        count = np.arange(1, steps.size + 1)
        wisOver = np.cumsum(wisStep) / count
        coverOver = 100 * np.cumsum(insideStep) / count
        for j in range(steps.size):
            target = (scores[:, 0] == key[0]) & (scores[:, 1] == key[1]) & (scores[:, 2] == steps[j])
            scores[target, 5] = coverOver[j]
            scores[target, 6] = wisOver[j]
    # the WIS of the baseline next to every row
    for i in range(scores.shape[0]):
        base = np.flatnonzero((scores[:, 0] == scores[i, 0]) & (scores[:, 1] == 0) & (scores[:, 2] == scores[i, 2]))
        if base.size:
            scores[i, 7] = scores[base[0], 6]
    return scores


def spatialWaveModelErrorIntervals(forecasts, DT, settings=None):
    """Widen forecast intervals by the model's own past errors.

    Port of ``spatialWaveModelErrorIntervals.m``.

    The prediction intervals of the toolbox come from the bootstrap refits
    and the error structure; both take the model as right. This function
    measures how far the model's earlier forecasts were from what was then
    observed and widens the intervals of a new forecast accordingly. The
    median forecast is not changed.

    ``forecasts``  one row per forecast date, model and step:
        ``[date number, model, step h, observation, 23 quantiles]``
    ``DT``         days per time unit of the data (1, 7 or 365)
    ``settings``   fit settings (None: the settings in force). Used:
        ``modelErrorWindow`` (3), ``modelErrorMinErrors`` (10),
        ``modelErrorMaxScale`` (20).

    Returns ``(adjusted, scales)``: the same rows with the quantiles widened
    (rows that could not be adjusted are returned as they were), and one row
    per row of ``forecasts``: ``[date number, model, step h, scale, number
    of past errors used]``. Scale 1 = not widened.

    HOW, for the forecast of model m from date D at step h:

    1. Past errors: the forecasts of the SAME model from EARLIER dates, at
       the steps within ``modelErrorWindow`` of h, and only where the
       observation was already known on date D.
    2. Each past error is measured against the half-width of its own 95%
       interval; 1 means the observation sat exactly on the interval limit.
    3. The scale is the 95% quantile of those values, at least 1 and at most
       ``modelErrorMaxScale``. With fewer than ``modelErrorMinErrors`` past
       errors the scale is 1.
    4. Every quantile is moved away from the median by the scale:
       ``q' = median + scale*(q - median)``, not below 0.

    The flat baseline (model 0) is left as it is.
    """
    if settings is None:
        from .settings import resolve_fit_settings

        settings = resolve_fit_settings(None)

    def field(name, default):
        if isinstance(settings, dict) and name in settings:
            return float(np.ravel(settings[name])[0])
        return default

    window = field("modelErrorWindow", 3)
    minErrors = field("modelErrorMinErrors", 10)
    maxScale = field("modelErrorMaxScale", 20)
    forecasts = np.asarray(forecasts, dtype=float)
    if forecasts.ndim != 2 or forecasts.shape[1] != 27:
        raise SpatialWaveError(
            "SpatialWave:ModelErrorIntervals",
            "forecasts must have 27 columns: date number, model, step, observation and 23 quantiles.",
        )
    if not (_is_real_scalar(DT) and DT > 0):
        raise SpatialWaveError(
            "SpatialWave:ModelErrorIntervals", "DT must be the number of days per time unit."
        )
    n = forecasts.shape[0]
    adjusted = forecasts.copy()
    scales = np.column_stack([forecasts[:, 0:3], np.ones(n), np.zeros(n)])

    # normalised error of every row (step 2)
    median1 = forecasts[:, 4 + 11]
    lower1 = forecasts[:, 4 + 1]
    upper1 = forecasts[:, 4 + 21]
    y = forecasts[:, 3]
    normalised = np.full(n, np.nan)
    for i in range(n):
        if not (math.isfinite(y[i]) and math.isfinite(median1[i]) and math.isfinite(lower1[i]) and math.isfinite(upper1[i])):
            continue
        if y[i] >= median1[i]:
            distance = y[i] - median1[i]
            halfWidth = upper1[i] - median1[i]
        else:
            distance = median1[i] - y[i]
            halfWidth = median1[i] - lower1[i]
        if distance == 0:
            normalised[i] = 0
        elif halfWidth > 0:
            normalised[i] = distance / halfWidth
        else:
            normalised[i] = math.inf  # an interval of no width that missed

    knownOn = forecasts[:, 0] + forecasts[:, 2] * DT  # the day the observation of a row became known
    for m in np.unique(forecasts[:, 1]):
        if m == 0:
            continue
        rowsModel = np.flatnonzero(forecasts[:, 1] == m)
        for i in rowsModel:
            D = forecasts[i, 0]
            h = forecasts[i, 2]
            past = rowsModel[
                (forecasts[rowsModel, 0] < D)
                & (knownOn[rowsModel] <= D)
                & (np.abs(forecasts[rowsModel, 2] - h) <= window)
                & ~np.isnan(normalised[rowsModel])
            ]
            scales[i, 4] = past.size
            if past.size < minErrors or not np.all(np.isfinite(forecasts[i, 4:27])):
                continue
            scale = min(max(_matlabQuantile(normalised[past], 0.95), 1), maxScale)
            scales[i, 3] = scale
            adjusted[i, 4:27] = np.maximum(median1[i] + scale * (forecasts[i, 4:27] - median1[i]), 0)
    return adjusted, scales


def _matlabQuantile(x, p):
    """``quantile(x, p)`` of MATLAB for a vector that may hold Inf."""
    x = np.sort(np.asarray(x, dtype=float).ravel())
    n = x.size
    position = n * p + 0.5  # one-based position among the sorted values
    if position <= 1:
        return float(x[0])
    if position >= n:
        return float(x[-1])
    lower = int(math.floor(position))
    weight = position - lower
    if weight == 0:
        return float(x[lower - 1])
    return float(x[lower - 1] * (1 - weight) + x[lower] * weight)
